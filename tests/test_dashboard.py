"""Tests of the dashboard."""

import unittest

import pandas as pd

from dashboard import Dashboard, DashboardData
from tests.helpers import make_cycle


def make_results(**changes) -> pd.DataFrame:
    """Return the results of two parts of run 8, with optional changes to columns."""
    table = {
        "run_id": 8, "run": "Example", "part_id": [1, 2], "start_s": [10.0, 40.0], "end_s": [30.0, 45.0],
        "faulty": [False, True], "truth": ["", "a1"], "alarm": [False, True],
        "alarm_s": [float("nan"), 42.5], "component": [None, "a1"], "cycle_part": [float("nan"), 2.0],
        "message": [None, "Check sensor a1."], "located": [False, True],
        "plc_flag": [False, True], "plc_s": [float("nan"), 44.0], "lead_s": [float("nan"), 1.5]}
    return pd.DataFrame(table | changes)


class DashboardTest(unittest.TestCase):
    """Check the data and the reactions of the dashboard on two artificial parts."""

    def setUp(self):
        """Create one normal part and one part with a stuck sensor a1."""
        self.events = make_cycle(("YA+ on", 10500), ("a0 off", 10700), ("a1 on", 12500),
                                 ("YA+ off", 12500), ("YA+ on", 40500), ("YA+ off", 45500))
        self.data = self.make_data(make_results())

    def make_data(self, results: pd.DataFrame, strict: pd.DataFrame | None = None) -> DashboardData:
        """Build the data with a network clock that is 0.5 s ahead of the PLC."""
        return DashboardData({8: self.events}, pd.Series({8: 0.5}), results,
                             results if strict is None else strict)

    def test_part_events_start_at_zero(self):
        """Only the events of the part are returned, counted from its start."""
        self.assertEqual(self.data.part_events(8, 2), make_cycle(("YA+ on", 0), ("YA+ off", 5000)))

    def test_explanation(self):
        """The findings contain the message, the PLC flag and the injected fault."""
        self.assertEqual(self.data.explain(8, 2), [
            ("Monitor", "Check sensor a1."), ("PLC", "Fault flag 4.0 s after loading started."),
            ("Injected fault", "a1")])
        self.assertEqual(self.data.explain(8, 1), [
            ("Monitor", "No alarm."), ("PLC", "No fault flag."), ("Injected fault", "None")])

    def test_alarm_during_previous_part(self):
        """If the alarm came one part earlier, both parts say so."""
        credited = make_results(cycle_part=[float("nan"), 1.0], alarm_s=[float("nan"), 20.0],
                                plc_s=[float("nan"), 25.0])
        strict = make_results(alarm=[True, False], alarm_s=[20.0, float("nan")],
                              plc_s=[float("nan"), 25.0], component=["a1", None], message=["Check sensor a1.", None])
        data = self.make_data(credited, strict)
        self.assertIn("fault of part 2 was already active", data.explain(8, 1)[0][1])
        self.assertIn("already raised during part 1", data.explain(8, 2)[0][1])
        self.assertIn("15.0 s after loading started. It belongs to the fault of part 2", data.explain(8, 1)[1][1])
        self.assertIn("during the part before", data.explain(8, 2)[1][1])

    def test_selection_updates_the_view(self):
        """The first part with an alarm is shown first; a new selection changes the view."""
        dashboard = Dashboard(self.data)
        self.assertEqual(dashboard.part_select.value, "2")
        self.assertIn("Check sensor a1", dashboard.findings.text)
        dashboard.part_select.value = "1"
        self.assertIn("No alarm", dashboard.findings.text)
        self.assertIn("part 1", dashboard.timeline.children[0].title.text)
