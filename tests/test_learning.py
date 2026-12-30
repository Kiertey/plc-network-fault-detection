"""Tests of the machine learning methods."""

import unittest

import pandas as pd

from machine_monitor.cycles import NormalCycleModel
from machine_monitor.learning import CycleFeatures, IsolationForestMethod, RandomForestMethod
from machine_monitor.signals import Event
from tests.helpers import make_cycle


class LearnedMethodTest(unittest.TestCase):
    """Check the features and both machine learning methods on simple data."""

    def setUp(self):
        """Create slightly varying normal cycles and cycles with a late sensor a1."""
        def cycle(shift: float, delay: float = 0) -> list[Event]:
            end = 2000 + shift + delay
            return make_cycle(("YA+ on", 0), ("a0 off", 200 + shift), ("a1 on", end), ("YA+ off", end))

        normal = [cycle(shift) for shift in range(-10, 11)]
        self.features = CycleFeatures(NormalCycleModel().fit(normal))
        self.data = self.features.table(normal + [cycle(shift, 5000) for shift in range(-10, 11)])
        self.labels = pd.Series(["normal"] * 21 + ["a1"] * 21)

    def test_features(self):
        """Large deviations are limited, and a missing step counts as late."""
        self.assertEqual(self.data["gap before a1 on"].iloc[[10, 31]].tolist(), [0.0, 1000.0])
        missing = self.features.describe(make_cycle(("YA+ on", 0), ("a0 off", 200)))
        self.assertEqual(missing["gap before a1 on"], 1000.0)
        self.assertEqual(missing["changes of a1"], -1)

    def test_isolation_forest_names_component(self):
        """The largest deviation leads to the late sensor."""
        method = IsolationForestMethod(self.features.component_of, seed=0).fit(self.data, self.labels)
        named = [name for name in method.components(self.data[21:]) if name]
        self.assertEqual(set(named), {"a1"})

    def test_random_forest_names_component(self):
        """The classifier separates normal cycles from cycles with a late sensor."""
        method = RandomForestMethod(seed=0).fit(self.data, self.labels)
        self.assertEqual(method.components(self.data.iloc[[10, 31]]), [None, "a1"])
