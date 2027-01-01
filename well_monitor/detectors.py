"""Fault detectors with one common interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline

from well_monitor.config import SEED
from well_monitor.exceptions import NotTrainedError

BASIC_LIMIT = 0.5


def balanced_weights(windows: pd.DataFrame) -> np.ndarray:
    """Let normal and faulty windows count the same, and every well the same within each event."""
    key = windows["event"].astype(str) + windows["well"]
    weight = 1 / key.map(key.value_counts())
    fault = windows["fault"]
    return np.where(fault, weight / weight[fault].sum(), weight / weight[~fault].sum()) * len(windows)


def alarm_limits(probability: pd.Series, group: pd.Series, learn: pd.Series) -> pd.Series:
    """Return the limit of each window: the level that is usual for its well, but at least 0.5."""
    usual = probability.where(learn).groupby(group).transform(lambda values: values.quantile(0.95))
    return usual.fillna(BASIC_LIMIT).clip(lower=BASIC_LIMIT)


def extra_trees(trees: int = 100) -> ExtraTreesClassifier:
    """Return the extremely randomised trees that both versions use."""
    return ExtraTreesClassifier(trees, min_samples_leaf=5, max_features=0.3, random_state=SEED)


class Detector(ABC):
    """Estimate for every window the probability of a fault and decide about an alarm."""

    name = ""

    @abstractmethod
    def train(self, real: pd.DataFrame, simulated: pd.DataFrame) -> Detector:
        """Learn from labelled windows and return the detector itself."""

    @abstractmethod
    def probability(self, windows: pd.DataFrame) -> np.ndarray:
        """Return the fault probability of every window."""

    def limits(self, probability: pd.Series, windows: pd.DataFrame) -> pd.Series:
        """Return the probability above which an alarm is raised. The basic limit is 0.5."""
        return pd.Series(BASIC_LIMIT, index=windows.index)


class TreeDetector(Detector):
    """A detector based on extremely randomised trees. Subclasses only choose the features.

    Another scikit-learn model can be given to compare it with the trees.
    """

    FEATURES: tuple[str, ...] = ()
    SIMULATED_SHARE = 0.5  # simulated windows count half as much as real windows

    def __init__(self, use_simulated: bool = True, trees: int = 100, model: Callable | None = None):
        """Choose the training data, the number of trees or a function that creates another model."""
        self.use_simulated = use_simulated
        self.trees = trees
        self.model = model
        self._model = None

    def _inputs(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the features of this detector, with 0 for sensors that are missing."""
        chosen = [column for column in windows if any(f"|{kind}_" in column for kind in self.FEATURES)]
        return windows[chosen].fillna(0)

    def train(self, real: pd.DataFrame, simulated: pd.DataFrame) -> TreeDetector:
        """Train the trees on real and, if wanted, simulated windows."""
        if real["fault"].nunique() < 2:
            raise ValueError("training needs normal and faulty windows")
        inputs, target, weight = self._inputs(real), real["fault"], balanced_weights(real)
        if self.use_simulated:
            extra = balanced_weights(simulated) * self.SIMULATED_SHARE * len(real) / len(simulated)
            inputs = pd.concat([inputs, self._inputs(simulated)])
            target, weight = pd.concat([target, simulated["fault"]]), np.r_[weight, extra]
        model = self.model() if self.model else extra_trees(self.trees)
        # a pipeline hands the weights on to its last step
        name = f"{model.steps[-1][0]}__sample_weight" if isinstance(model, Pipeline) else "sample_weight"
        self._model = model.fit(inputs, target, **{name: weight})
        return self

    def probability(self, windows: pd.DataFrame) -> np.ndarray:
        """Return the fault probability of every window."""
        if self._model is None:
            raise NotTrainedError(f"the detector '{self.name}' was not trained yet")
        return self._model.predict_proba(self._inputs(windows))[:, 1]


class FirstVersion(TreeDetector):
    """The starting point: plain sensor values, real data only, and the basic limit."""

    name, FEATURES = "First version", ("raw",)

    def __init__(self, use_simulated: bool = False, trees: int = 100):
        """Use real data only unless told otherwise."""
        super().__init__(use_simulated, trees)


class RecentPast(TreeDetector):
    """Compare the last hour with the earlier part of the same recording."""

    name, FEATURES = "Recent past", ("rel",)


class OwnNormal(TreeDetector):
    """Compare the last hour also with the learning period of the same well."""

    name, FEATURES = "Own normal", ("rel", "own", "own_unusual")


class CombinedDetector(Detector):
    """Average several detectors and give each well its own alarm limit."""

    name = "Improved"

    def __init__(self, members: list[Detector] | None = None):
        """Combine the given detectors, by default the recent past and the own normal operation."""
        self.members = [RecentPast(), OwnNormal()] if members is None else members
        if not self.members:
            raise ValueError("a combined detector needs at least one member")

    def train(self, real: pd.DataFrame, simulated: pd.DataFrame) -> CombinedDetector:
        """Train every member on the same windows."""
        for member in self.members:
            member.train(real, simulated)
        return self

    def probability(self, windows: pd.DataFrame) -> np.ndarray:
        """Return the mean probability of all members."""
        return np.mean([member.probability(windows) for member in self.members], axis=0)

    def limits(self, probability: pd.Series, windows: pd.DataFrame) -> pd.Series:
        """Take the limit of each well from its learning period."""
        group = windows["block"] if "block" in windows else windows["well"]
        return alarm_limits(probability, group, windows["learn"])
