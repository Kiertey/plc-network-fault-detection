"""Tests of cycles, normal model, detectors and diagnosis rules."""

import unittest

from machine_monitor.cycles import CycleSplitter, MadToleranceModel, NormalCycleModel, StepToleranceModel
from machine_monitor.detection import SequenceDetector, TimingDetector
from machine_monitor.diagnosis import FaultDiagnoser
from machine_monitor.exceptions import MonitorError
from tests.helpers import NORMAL_EXAMPLE, make_cycle


class SplitterTest(unittest.TestCase):
    """Check how a stream of events is cut into cycles."""

    def test_two_cycles(self):
        """Every start opens a new cycle, and arrivals are ignored."""
        stream = make_cycle(("a0 on", 0), ("YA+ on", 100), ("B1 on", 200), ("YC- off", 300),
                            ("YA+ on", 400), ("YC- off", 700))
        cycles = CycleSplitter().split(stream)
        self.assertEqual([cycle.start_ms for cycle in cycles], [100, 400])
        self.assertEqual(cycles[0].events, make_cycle(("YA+ on", 0), ("YC- off", 200)))
        self.assertEqual(cycles[1].events, make_cycle(("YA+ on", 0), ("YC- off", 300)))

    def test_no_cycle(self):
        """A stream without loading contains no cycle."""
        self.assertEqual(CycleSplitter().split(make_cycle(("a0 on", 0))), [])


class DiagnosisTest(unittest.TestCase):
    """Check model, detectors and diagnosis rules on short cycles."""

    def setUp(self):
        """Learn a four-step cycle with a largest deviation of 50 ms."""
        slower = [("YA+ on", 0), ("a0 off", 200), ("a1 on", 2050), ("YA+ off", 2050)]
        self.model = NormalCycleModel(2).fit(
            [make_cycle(*NORMAL_EXAMPLE), make_cycle(*NORMAL_EXAMPLE), make_cycle(*slower)])
        self.diagnoser = FaultDiagnoser([SequenceDetector(self.model), TimingDetector(self.model)])

    def check(self, events: list, kind: str, component: str, time_ms: float):
        """Assert kind, component and time of the diagnosis."""
        result = self.diagnoser.diagnose(make_cycle(*events))
        self.assertEqual((result.alarm.kind, result.component, result.alarm.time_ms),
                         (kind, component, time_ms))

    def test_tolerance(self):
        """The tolerance is the factor times the largest deviation."""
        self.assertEqual(self.model.tolerance_ms, 100)

    def test_tolerance_variants(self):
        """The variants give each step its own tolerance, but never less than the lower limit."""
        slower = [("YA+ on", 0), ("a0 off", 200), ("a1 on", 2050), ("YA+ off", 2050)]
        cycles = [make_cycle(*NORMAL_EXAMPLE), make_cycle(*NORMAL_EXAMPLE), make_cycle(*slower)]
        self.assertEqual(StepToleranceModel(2).fit(cycles).tolerances_ms, [0, 20, 100, 20])
        self.assertEqual(MadToleranceModel(2).fit(cycles).tolerances_ms, [0, 20, 20, 20])

    def test_different_orders_are_rejected(self):
        """The model needs one common step order."""
        with self.assertRaises(MonitorError):
            NormalCycleModel().fit([make_cycle(("a0 on", 0)), make_cycle(("a1 on", 0))])

    def test_normal_cycle(self):
        """A normal cycle raises no alarm."""
        self.assertIsNone(self.diagnoser.diagnose(make_cycle(*NORMAL_EXAMPLE)).alarm)

    def test_missing_movement_names_valve(self):
        """Rule 1: the cylinder does not move, so the valve is named."""
        self.check(NORMAL_EXAMPLE[:1], "overdue", "YA+", 300)

    def test_late_step_names_sensor(self):
        """Rule 2: the movement starts but its end is not reported in time."""
        self.check(NORMAL_EXAMPLE[:2] + [("a1 on", 6000), ("YA+ off", 6000)], "overdue", "a1", 2100)

    def test_skipped_step_names_sensor(self):
        """Rule 2: the following step arrives in time without the expected one."""
        self.check(NORMAL_EXAMPLE[:2] + [("YA+ off", 2000)], "skipped", "a1", 2000)

    def test_unexpected_step_names_changed_signal(self):
        """Rule 3: a foreign signal changes."""
        self.check(NORMAL_EXAMPLE[:1] + [("c0 off", 100)], "unexpected", "c0", 100)

    def test_change_after_complete_cycle(self):
        """Rule 3: a signal changes although the cycle is finished."""
        self.check(NORMAL_EXAMPLE + [("c1 on", 2500)], "unexpected", "c1", 2500)

    def test_early_step(self):
        """Rule 3: the expected step comes too soon."""
        self.check(NORMAL_EXAMPLE[:2] + [("a1 on", 500)], "early", "a1", 500)

    def test_invalid_tolerance_factor(self):
        """A tolerance of zero makes no sense."""
        with self.assertRaises(ValueError):
            NormalCycleModel(0)
