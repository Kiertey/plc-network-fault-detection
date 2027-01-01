"""Compare the extremely randomised trees with other models inside the improved detector."""

from __future__ import annotations

from functools import partial

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from well_monitor.config import GROUPINGS, SEED
from well_monitor.detectors import CombinedDetector, OwnNormal, RecentPast, extra_trees
from well_monitor.evaluation import Evaluator, NewWells, measures, range_by_wells, rates


def random_forest() -> RandomForestClassifier:
    """Return a random forest with the same settings as the extremely randomised trees."""
    return RandomForestClassifier(100, min_samples_leaf=5, max_features=0.3, random_state=SEED)


def gradient_boosting() -> HistGradientBoostingClassifier:
    """Return gradient boosting with the usual settings."""
    return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)


def logistic_regression():
    """Return a linear model on scaled values with the usual settings."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def neural_network():
    """Return a neural network with one hidden layer of 100 neurons, the usual settings."""
    return make_pipeline(StandardScaler(), MLPClassifier(random_state=SEED))


MODELS = {"Extremely randomised trees": extra_trees, "Random forest": random_forest,
          "Gradient boosting": gradient_boosting, "Logistic regression": logistic_regression,
          "Neural network": neural_network}


def improved_with(model) -> CombinedDetector:
    """Return the improved detector with another model. Everything else stays the same."""
    return CombinedDetector([RecentPast(model=model), OwnNormal(model=model)])


def compare_models(real: pd.DataFrame, simulated: pd.DataFrame, models: dict | None = None) -> pd.DataFrame:
    """Test every model on the same new wells and compare its score with that of the first model."""
    evaluator, found, rows = Evaluator(real, simulated), {}, []
    for name, model in (models or MODELS).items():
        tables, results = [], []
        for plan in map(NewWells, GROUPINGS):
            alarm = evaluator.judge(plan, partial(improved_with, model))["alarm"]
            tables.append(rates(alarm, real))
            results.append(measures(alarm, real))
        found[name] = sum(tables) / len(tables)
        each = pd.DataFrame(results)
        gain = range_by_wells(next(iter(found.values())), found[name])["gain"]
        rows.append({"model": name, **each.mean(), "lowest_score": each["score"].min(),
                     "highest_score": each["score"].max(), "difference_lower": gain[0], "difference_upper": gain[1]})
        print(f"  {name}: done", flush=True)
    return pd.DataFrame(rows)
