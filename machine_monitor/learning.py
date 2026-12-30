"""Machine learning methods for comparison with the monitor."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable

import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from machine_monitor.config import COMPONENTS, NORMAL_RUN, TEST_RUNS
from machine_monitor.cycles import NormalCycleModel
from machine_monitor.diagnosis import FaultDiagnoser
from machine_monitor.evaluation import Evaluator, ReferenceData
from machine_monitor.signals import Event


class CycleFeatures:
    """Describe a cycle of any length through a fixed set of numbers."""

    LIMIT_MS = 1000.0
    COUNT_LIMIT = 2

    def __init__(self, model: NormalCycleModel):
        """Use the normal cycle as the point of comparison."""
        self.model = model
        self.usual_counts = self._count(Event(name, 0.0) for name in model.order)
        gap_components = {f"gap before {name}": FaultDiagnoser.MOVED_BY.get(name, name.split()[0])
                          for name in model.order[1:]}
        count_components = {f"changes of {name}": name for name in COMPONENTS["name"]}
        self.component_of = gap_components | count_components  # feature name -> component

    @staticmethod
    def _count(cycle) -> dict[str, int]:
        """Count the changes of every signal."""
        counts = dict.fromkeys(COMPONENTS["name"], 0)
        for event in cycle:
            counts[event.name.split()[0]] += 1
        return counts

    def describe(self, cycle: list[Event]) -> dict[str, float]:
        """Return the features of one cycle."""
        first = {}
        for event in cycle:
            first.setdefault(event.name, event.time_ms)
        features = {}
        for step in range(1, len(self.model.order)):
            before, name = self.model.order[step - 1], self.model.order[step]
            deviation = self.LIMIT_MS
            if before in first and name in first:
                deviation = first[name] - first[before] - self.model.usual_gap[step]
            features[f"gap before {name}"] = min(max(deviation, -self.LIMIT_MS), self.LIMIT_MS)
        for name, count in self._count(cycle).items():
            difference = count - self.usual_counts[name]
            features[f"changes of {name}"] = min(max(difference, -self.COUNT_LIMIT), self.COUNT_LIMIT)
        return features

    def table(self, cycles: list[list[Event]]) -> pd.DataFrame:
        """Return one row of features per cycle."""
        return pd.DataFrame([self.describe(cycle) for cycle in cycles], dtype=float)


class LearnedMethod(ABC):
    """A machine learning method that names a component for each abnormal cycle."""

    NORMAL = "normal"

    @abstractmethod
    def fit(self, features: pd.DataFrame, labels: pd.Series) -> LearnedMethod:
        """Learn from cycles whose labels are 'normal' or the name of a component."""

    @abstractmethod
    def components(self, features: pd.DataFrame) -> list[str | None]:
        """Return the named component of each cycle, or None for a normal cycle."""


class IsolationForestMethod(LearnedMethod):
    """Detect unusual cycles, then name the component from the largest deviation."""

    def __init__(self, component_of: dict[str, str], seed: int):
        """Set the component behind each feature and the random seed."""
        self.component_of = component_of
        self.forest = IsolationForest(random_state=seed)

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> IsolationForestMethod:
        """Learn from the normal cycles only."""
        normal = features[labels == self.NORMAL]
        self.forest.fit(normal)
        is_gap = features.columns.str.startswith("gap")
        smallest_scale = pd.Series([5.0 if gap else 0.5 for gap in is_gap], index=features.columns)
        self.centre, self.scale = normal.median(), normal.std().clip(lower=smallest_scale)
        return self

    def components(self, features: pd.DataFrame) -> list[str | None]:
        """Name a component for every cycle that the forest calls abnormal."""
        largest = ((features - self.centre).abs() / self.scale).idxmax(axis=1)
        abnormal = self.forest.predict(features) == -1
        return [self.component_of[name] if flag else None for name, flag in zip(largest, abnormal)]


class RandomForestMethod(LearnedMethod):
    """Predict the faulty component directly from labelled examples."""

    def __init__(self, seed: int):
        """Create a forest that gives rare components the same weight as normal cycles."""
        self.forest = RandomForestClassifier(class_weight="balanced", random_state=seed)

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> RandomForestMethod:
        """Learn from normal and faulty cycles."""
        self.forest.fit(features, labels)
        return self

    def components(self, features: pd.DataFrame) -> list[str | None]:
        """Return the predicted component, or None if 'normal' is predicted."""
        return [None if label == self.NORMAL else label for label in self.forest.predict(features)]


class LearningExperiment:
    """Test learned methods on the same cycles and with the same rules as the monitor."""

    def __init__(self, cycles: list[list[Event]], monitor_table: pd.DataFrame,
                 model: NormalCycleModel, reference: ReferenceData):
        """Prepare features and labels. The cycles must be in the order of the table."""
        if len(cycles) != len(monitor_table):
            raise ValueError("Each cycle needs exactly one row in the table")
        self.describer = CycleFeatures(model)
        self.features = self.describer.table(cycles)
        self.monitor_table = monitor_table.reset_index(drop=True)
        self.reference = reference
        self.labels = reference.cycle_labels(self.monitor_table)

    def isolation_forest(self, seed: int) -> pd.DataFrame:
        """Diagnose the test runs after learning from the normal run only."""
        return self._diagnose(IsolationForestMethod(self.describer.component_of, seed),
                              lambda run_id: self.monitor_table["run_id"] == NORMAL_RUN)

    def random_forest(self, seed: int) -> pd.DataFrame:
        """Diagnose each test run after learning from all other runs."""
        return self._diagnose(RandomForestMethod(seed),
                              lambda run_id: self.monitor_table["run_id"] != run_id)

    def _diagnose(self, method: LearnedMethod, training_rows: Callable) -> pd.DataFrame:
        """Apply a method to all test runs and return the layout of 'diagnoses'."""
        table = self.monitor_table.assign(alarm_s=None, kind=None, component=None, message="")
        for run_id in TEST_RUNS:
            tested = table["run_id"] == run_id
            trained = self.labels.notna() & training_rows(run_id)
            method.fit(self.features[trained], self.labels[trained])
            table.loc[tested, "component"] = method.components(self.features[tested])
        found = table["component"].notna()
        table.loc[found, "alarm_s"] = table["start_s"] + table["duration_s"]
        table.loc[found, "kind"] = "learned"
        return table

    def summarise(self, table: pd.DataFrame) -> dict[str, float]:
        """Return the measures of one set of diagnoses on the test runs."""
        normal_count = Evaluator(self.reference.evaluate(table))
        strict_count = Evaluator(self.reference.evaluate(table, strict=True))
        return {"Faults detected": normal_count.faulty["alarm"].sum(),
                "Component correct": normal_count.faulty["located"].sum(),
                "Component correct, strict": strict_count.faulty["located"].sum(),
                "Other parts flagged": normal_count.others["alarm"].sum(),
                "Median lead (s)": normal_count.faulty["lead_s"].median()}

    def compare(self, seeds: Iterable[int]) -> dict[str, pd.DataFrame]:
        """Return the measures of every method, with one row per repetition."""
        seeds = list(seeds)
        return {
            "Network monitor": pd.DataFrame([self.summarise(self.monitor_table)]),
            "Isolation Forest": pd.DataFrame([self.summarise(self.isolation_forest(seed)) for seed in seeds]),
            "Random Forest": pd.DataFrame([self.summarise(self.random_forest(seed)) for seed in seeds]),
        }


def format_trials(trials: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a table with the mean and, for repeated tests, the range of each measure."""
    rows = {}
    for name, table in trials.items():
        rows[name] = {
            measure: f"{values.mean():.0f} ({values.min():.0f} to {values.max():.0f})"
            if len(values) > 1 else f"{values.mean():.0f}"
            for measure, values in table.drop(columns="Median lead (s)").items()}
        rows[name]["Median lead (s)"] = round(table["Median lead (s)"].mean(), 1)
    return pd.DataFrame(rows).T
