"""Tests of the evaluation measures."""

import unittest

import pandas as pd

from machine_monitor.evaluation import Evaluator, ReferenceData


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

    def test_classification(self):
        """The four measures match a small example calculated by hand."""
        table = pd.DataFrame({"run_id": 3, "faulty": [True] * 4 + [False] * 5})
        measures = Evaluator(table, runs=(3,)).classification(detected=3, flagged=1)
        self.assertEqual([round(value, 1) for value in measures.values()], [75.0, 75.0, 75.0, 80.0])

    def test_by_fault_type(self):
        """Parts of a delay run are counted separately from all other faulty parts."""
        table = pd.DataFrame({"run_id": [3, 4, 4, 4], "faulty": [True, True, True, False],
                              "alarm": [True, True, True, True], "plc_flag": [True, False, False, False]})
        result = Evaluator(table, runs=(3, 4)).by_fault_type()
        self.assertEqual(result.loc["Delays"].tolist(), [2, 2, 0])
        self.assertEqual(result.loc["Other faults"].tolist(), [1, 1, 1])


class CountingTest(unittest.TestCase):
    """Check both ways of counting on two parts: the fault of part 2 is active during part 1."""

    def setUp(self):
        """Create a log in which part 2 has two faults, and an alarm and a PLC flag during part 1."""
        nothing = float("nan")
        log = pd.DataFrame({
            "run_id": 3, "part_id": [1, 2, 2, 2], "event": ["YA+ on", "B1 on", "B1 on", "YA+ on"],
            "time_s": [0.0, 20.0, 21.0, 30.0], "true_sensor": [nothing, "a1", "a1", "a1"],
            "true_valve": [nothing, "YB+", "YB+", "YB+"], "anomaly": 0, "plc_fault": [0, 0, 1, 0]})
        diagnoses = pd.DataFrame({
            "source": "Network", "run_id": 3, "cycle": [1, 2], "start_s": [0.0, 30.0], "duration_s": 24.0,
            "alarm_s": [20.5, nothing], "kind": ["unexpected", None], "component": ["a1", None], "message": ""})
        reference = ReferenceData(log, pd.Series({3: 0.0}))
        self.main = Evaluator(reference.evaluate(diagnoses), runs=(3,))
        self.later = Evaluator(reference.evaluate(diagnoses, retrospective=True), runs=(3,))

    def test_main_count(self):
        """Alarm and PLC flag count for the part during which they were raised."""
        self.assertEqual((self.main.faulty["alarm"].sum(), self.main.others["alarm"].sum()), (0, 1))
        self.assertEqual((self.main.faulty["plc_flag"].sum(), self.main.others["plc_flag"].sum()), (0, 1))

    def test_retrospective_count(self):
        """Alarm and PLC flag count for the part whose fault was active."""
        self.assertEqual((self.later.faulty["alarm"].sum(), self.later.others["alarm"].sum()), (1, 0))
        self.assertEqual((self.later.faulty["plc_flag"].sum(), self.later.others["plc_flag"].sum()), (1, 0))

    def test_two_faults_in_one_part(self):
        """One named component is correct but does not identify both faults."""
        self.assertEqual(self.later.component_total, 2)
        self.assertEqual(self.later.faulty["located"].sum(), 1)
        self.assertEqual(self.later.faulty["identified"].sum(), 0)
