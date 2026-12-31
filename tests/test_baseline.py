"""Tests of the cycle time baseline."""

import unittest

from machine_monitor.baseline import CycleTimeBaseline
from machine_monitor.exceptions import MonitorError
from tests.helpers import NORMAL_EXAMPLE, make_cycle


class CycleTimeBaselineTest(unittest.TestCase):
    """Check the limit and the alarm on short cycles."""

    def setUp(self):
        """Learn cycles of 2000, 2000 and 2050 ms: usual duration 2000 ms, largest deviation 50 ms."""
        slower = make_cycle(*NORMAL_EXAMPLE[:-1], ("YA+ off", 2050))
        self.baseline = CycleTimeBaseline(2).fit(
            [make_cycle(*NORMAL_EXAMPLE), slower, make_cycle(*NORMAL_EXAMPLE)])

    def test_limit(self):
        """The limit is the usual duration plus the factor times the largest deviation."""
        self.assertEqual(self.baseline.limit_ms, 2100)

    def test_slow_cycle(self):
        """The alarm comes when the limit is passed and names no component."""
        result = self.baseline.diagnose(make_cycle(("YA+ on", 0), ("YA+ off", 2101)))
        self.assertEqual((result.alarm.time_ms, result.component), (2100, None))

    def test_unfinished_cycle(self):
        """A cycle without its last step also exceeds the limit."""
        self.assertEqual(self.baseline.diagnose(make_cycle(("YA+ on", 0), ("a0 off", 200))).alarm.time_ms, 2100)

    def test_wrong_step_is_missed(self):
        """A cycle that is finished in time raises no alarm, even if one of its steps is wrong."""
        cycle = make_cycle(("YA+ on", 0), ("c0 off", 300), ("YA+ off", 2100))
        self.assertIsNone(self.baseline.diagnose(cycle).alarm)

    def test_needs_normal_cycles(self):
        """The baseline rejects a wrong factor, an empty run and use before learning."""
        with self.assertRaises(ValueError):
            CycleTimeBaseline(0)
        with self.assertRaises(MonitorError):
            CycleTimeBaseline().fit([])
        with self.assertRaises(MonitorError):
            CycleTimeBaseline().diagnose(make_cycle(*NORMAL_EXAMPLE))


if __name__ == "__main__":
    unittest.main()
