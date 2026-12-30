"""Tests of the evaluation measures."""

import unittest

import pandas as pd

from machine_monitor.evaluation import Evaluator


class EvaluatorTest(unittest.TestCase):
    """Check the statistics used in the evaluation."""

    def test_wilson_interval(self):
        """The interval matches the known value for 5 of 10 cases."""
        low, high = Evaluator.wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)

    def test_wilson_needs_cases(self):
        """A rate without cases is rejected."""
        with self.assertRaises(ValueError):
            Evaluator.wilson(0, 0)

    def test_lost_time(self):
        """Lost time is the duration beyond a normal cycle, split by PLC flag."""
        table = pd.DataFrame({
            "run_id": 3, "run": "Example", "faulty": [True, True, False], "start_s": 0.0,
            "end_s": [50.0, 30.0, 90.0], "plc_flag": [True, False, False],
            "lead_s": [8.0, float("nan"), float("nan")]})
        lost = Evaluator(table, runs=(3,)).lost_time(normal_s=24.0).loc["Example"]
        self.assertEqual(lost.tolist(), [26.0, 6.0, 8.0])
