"""Tests of the dashboard."""

import unittest

import pandas as pd

from dashboard import Dashboard, DashboardData
from machine_monitor.evaluation import Evaluator
from tests.helpers import make_cycle


def make_results(**changes) -> pd.DataFrame:
    """Return the results of two parts of run 8, with optional changes to columns."""
    table = {
        "run_id": 8, "run": "Example", "part_id": [1, 2], "start_s": [10.0, 40.0], "end_s": [30.0, 45.0],
        "faulty": [False, True], "truth": ["", "a1"], "alarm": [False, True],
        "alarm_s": [float("nan"), 42.5], "component": [None, "a1"], "cycle_part": [float("nan"), 2.0],
        "message": [None, "Check sensor a1."], "kind": [None, "overdue"],
        "injected": [set(), {"a1"}], "located": [False, True], "identified": [False, True],
        "plc_flag": [False, True], "plc_s": [float("nan"), 44.0], "lead_s": [float("nan"), 1.5]}
    return pd.DataFrame(table | changes)


class DashboardTest(unittest.TestCase):
    """Check the data and the reactions of the dashboard on two artificial parts."""

    def setUp(self):
        """Create one normal part and one part with a stuck sensor a1."""
        self.events = make_cycle(("YA+ on", 10500), ("a0 off", 10700), ("a1 on", 12500),
                                 ("YA+ off", 12500), ("YA+ on", 40500), ("YA+ off", 45500))
        self.data = self.make_data(make_results())

    def make_data(self, results: pd.DataFrame, retrospective: pd.DataFrame | None = None) -> DashboardData:
        """Build the data with a network clock that is 0.5 s ahead of the PLC."""
        return DashboardData({8: self.events}, pd.Series({8: 0.5}), results,
                             results if retrospective is None else retrospective)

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
        retrospective = make_results(cycle_part=[float("nan"), 1.0], alarm_s=[float("nan"), 20.0],
                                     plc_s=[float("nan"), 25.0])
        results = make_results(alarm=[True, False], alarm_s=[20.0, float("nan")], plc_flag=[True, False],
                               plc_s=[25.0, float("nan")], component=["a1", None],
                               message=["Check sensor a1.", None])
        data = self.make_data(results, retrospective)
        self.assertIn("fault of part 2 was already active", data.explain(8, 1)[0][1])
        self.assertIn("already raised during part 1", data.explain(8, 2)[0][1])
        self.assertIn("15.0 s after loading started. It belongs to the fault of part 2", data.explain(8, 1)[1][1])
        self.assertIn("during the part before", data.explain(8, 2)[1][1])

    def make_dashboard(self) -> Dashboard:
        """Build the page. Runs 1 and 3 supply the normal cycle time and the test results."""
        tables = [make_results(run_id=run) for run in (1, 3, 8)]
        shifts = pd.Series({1: 0.5, 3: 0.5, 8: 0.5})
        events = dict.fromkeys((1, 3, 8), self.events)
        return Dashboard(DashboardData(events, shifts, pd.concat(tables), pd.concat(tables)))

    def test_paused_view_is_complete(self):
        """The first part with an alarm is shown first; another selection changes the view."""
        dashboard = self.make_dashboard()
        self.assertEqual(dashboard.part, 2)
        self.assertIn("Check sensor a1", dashboard._findings.object)
        self.assertEqual(dashboard._tiles["overdue"].severity, "warning")
        self.assertEqual(dashboard._tiles["early"].severity, "success")
        dashboard.part = 1
        self.assertIn("No alarm", dashboard._findings.object)
        self.assertIn("part 1", dashboard._timeline_pane.object.title.text)

    def test_replay_reveals_the_alarm_in_time(self):
        """The alarm at 2.5 s and the PLC flag at 4 s appear only when the replay reaches them."""
        dashboard = self.make_dashboard()
        dashboard.running, dashboard.speed = True, 20  # one tick is five seconds
        dashboard.part = 1
        dashboard.part = 2
        self.assertEqual((dashboard.second, dashboard._status.label), (0, "No alarm"))
        self.assertNotIn("a1", dashboard._findings.object)
        self.assertEqual(dashboard._parts.value["truth"].iloc[0], "...")
        dashboard.speed = 5  # one tick is 1.25 seconds
        for expected in ("No alarm", "Check a1", "Check a1", "PLC fault flag, check a1"):
            dashboard._tick()
            self.assertEqual(dashboard._status.label, expected)
        self.assertEqual(dashboard._parts.value["truth"].iloc[0], "a1")
        dashboard._tick()
        self.assertFalse(dashboard.running)  # the last part is finished

    def test_restart(self):
        """A restart replays the run from its first part."""
        dashboard = self.make_dashboard()
        dashboard.param.trigger("restart")
        self.assertEqual((dashboard.running, dashboard.part, dashboard.second), (True, 1, 0))
        dashboard.running = False

    def test_results_of_all_runs(self):
        """The result table contains the counts of the test runs."""
        dashboard = self.make_dashboard()
        text = dashboard._result_text(Evaluator(dashboard.data.results))
        self.assertIn("| Faulty parts detected | 1 of 1 ", text)
