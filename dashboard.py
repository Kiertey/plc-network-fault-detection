"""Show the results of the monitor in a simple local dashboard.

Usage:
    python dashboard.py
    python dashboard.py --port 5010
"""

from __future__ import annotations

import argparse
import sys
from html import escape

import pandas as pd
from bokeh.document import Document
from bokeh.layouts import column, row
from bokeh.models import Div, Select
from bokeh.server.server import Server

from machine_monitor.charts import Visualizer
from machine_monitor.config import COMPONENTS, LOG_DIR, NETWORK_DIR, RUN_NAMES
from machine_monitor.database import DatabaseManager
from machine_monitor.diagnosis import build_diagnoser, diagnose_source
from machine_monitor.evaluation import Evaluator, ReferenceData
from machine_monitor.exceptions import MonitorError
from machine_monitor.plc_log import EventLogLoader
from machine_monitor.signals import Event, load_network_events
from machine_monitor.sources import NetworkSource, PlcLogSource, compare_sources


class DashboardData:
    """Results and signal events that the dashboard displays."""

    def __init__(self, events: dict[int, list[Event]], clock_offset_s: pd.Series,
                 results: pd.DataFrame, strict_results: pd.DataFrame):
        """Store the events of each run and one row of results per part."""
        self.events = events
        self.clock_offset_s = clock_offset_s
        self.results = results
        # Strict results keep every alarm with the part during which it was raised.
        self.strict_results = strict_results

    @classmethod
    def load(cls) -> DashboardData:
        """Run the monitor on the network traffic of all runs."""
        database = DatabaseManager("sqlite://")
        try:
            database.save("components", COMPONENTS)
            database.save("network_events", load_network_events(NETWORK_DIR))
            database.save("plc_events", EventLogLoader(LOG_DIR).load_all())
            network, log = NetworkSource(database), PlcLogSource(database)
            comparison = pd.DataFrame(
                [compare_sources(network, log, run_id) for run_id in RUN_NAMES]).set_index("run_id")
            clock_offset_s = comparison["Clock offset (ms)"] / 1000
            reference = ReferenceData(database.read_plc_log(), clock_offset_s)
            diagnoses = diagnose_source(network, build_diagnoser(network))
            events = {run_id: network.events(run_id) for run_id in RUN_NAMES}
        finally:
            database.close()
        return cls(events, clock_offset_s, reference.evaluate(diagnoses),
                   reference.evaluate(diagnoses, strict=True))

    @staticmethod
    def _row(table: pd.DataFrame, run_id: int, part_id: int) -> pd.Series:
        """Return the row of one part."""
        return table[(table["run_id"] == run_id) & (table["part_id"] == part_id)].iloc[0]

    def part(self, run_id: int, part_id: int) -> pd.Series:
        """Return the results of one part, with the alarm raised during this part."""
        return self._row(self.strict_results, run_id, part_id)

    def part_events(self, run_id: int, part_id: int) -> list[Event]:
        """Return the events of one part, with times counted from the start of loading."""
        part = self.part(run_id, part_id)
        start_ms = (part["start_s"] + self.clock_offset_s[run_id]) * 1000
        length_ms = (part["end_s"] - part["start_s"]) * 1000
        shifted = [Event(event.name, event.time_ms - start_ms) for event in self.events[run_id]]
        return [event for event in shifted if -0.5 <= event.time_ms <= length_ms + 0.5]

    def plc_flag(self, run_id: int, part_id: int) -> tuple[float, int] | None:
        """Return time and faulty part of the PLC flag that was raised during this part."""
        part = self.part(run_id, part_id)
        rows = self.results[self.results["run_id"] == run_id]
        next_start = rows.loc[rows["start_s"] > part["start_s"], "start_s"].min()
        flagged = rows[(rows["plc_s"] >= part["start_s"]) & ~(rows["plc_s"] >= next_start)]
        if flagged.empty:
            return None
        return flagged["plc_s"].iloc[0] - part["start_s"], int(flagged["part_id"].iloc[0])

    def explain(self, run_id: int, part_id: int) -> list[tuple[str, str]]:
        """Return the findings for one part as pairs of label and text."""
        part, credited = self.part(run_id, part_id), self._row(self.results, run_id, part_id)
        if part["alarm"]:
            monitor = part["message"]
            owner = self.results[(self.results["run_id"] == run_id)
                                 & (self.results["cycle_part"] == part_id)
                                 & (self.results["part_id"] != part_id)]
            if not part["faulty"] and len(owner):
                monitor += f" The fault of part {owner['part_id'].iloc[0]} was already active."
        elif credited["alarm"]:
            monitor = (f"The alarm was already raised during part {credited['cycle_part']:.0f}: "
                       f"{credited['message']}")
        else:
            monitor = "No alarm."
        flag = self.plc_flag(run_id, part_id)
        if flag:
            plc = f"Fault flag {flag[0]:.1f} s after loading started."
            if flag[1] != part_id:
                plc += f" It belongs to the fault of part {flag[1]}."
        elif part["plc_flag"]:
            plc = "The fault flag was already raised during the part before."
        else:
            plc = "No fault flag."
        return [("Monitor", monitor), ("PLC", plc),
                ("Injected fault", part["truth"] if part["faulty"] else "None")]

    def part_options(self, run_id: int) -> list[tuple[str, str]]:
        """Return the parts of one run for the selection list, marked if there was an alarm."""
        rows = self.strict_results[self.strict_results["run_id"] == run_id].sort_values("part_id")
        return [(str(part), f"Part {part}" + (f" (alarm: {component})" if alarm else ""))
                for part, alarm, component in zip(rows["part_id"], rows["alarm"], rows["component"])]

    def first_part(self, run_id: int) -> int:
        """Return the first part of a run with an alarm, or the first part."""
        rows = self.strict_results[self.strict_results["run_id"] == run_id].sort_values("part_id")
        alarms = rows[rows["alarm"]]
        return int((alarms if len(alarms) else rows)["part_id"].iloc[0])


class Dashboard:
    """Arrange key figures, the view of one part and the overview of all test runs."""

    START_RUN = 8
    NORMAL_SECONDS = 24.5
    WIDTH = 860

    def __init__(self, data: DashboardData):
        """Create the controls and connect them to the view of one part."""
        self.data = data
        self.charts = Visualizer()
        self.run_select = Select(title="Run", value=str(self.START_RUN), width=300,
                                 options=[(str(run), f"Run {run:02d}: {name}")
                                          for run, name in RUN_NAMES.items()])
        self.part_select = Select(title="Part", width=300)
        self.findings = Div(width=self.WIDTH)
        self.timeline = column()
        self._fill_parts()
        self._show_part()
        self.run_select.on_change("value", self._run_changed)
        self.part_select.on_change("value", self._part_changed)

    def layout(self):
        """Return the complete page."""
        evaluator = Evaluator(self.data.results)
        return column(
            self._heading("Listening to the Machine", "Fault detection from industrial network traffic", 26),
            self._key_figures(evaluator),
            self._heading("One part in detail",
                          "Choose a run and a part. Parts with an alarm are marked in the list.", 18),
            row(self.run_select, self.part_select),
            self.findings,
            self.timeline,
            self._heading("All test runs", "Faults found by the monitor and by the PLC", 18),
            self.charts.detection_by_run(evaluator.per_run()),
            margin=(16, 24, 24, 24),
        )

    def _heading(self, title: str, subtitle: str, size: int) -> Div:
        """Return a heading with a short explanation."""
        return Div(width=self.WIDTH, margin=(16, 5, 5, 5), text=(
            f"<div style='font-size:{size}px;font-weight:600;color:{Visualizer.INK}'>{title}</div>"
            f"<div style='font-size:14px;color:{Visualizer.MUTED}'>{subtitle}</div>"))

    def _key_figures(self, evaluator: Evaluator) -> Div:
        """Return the four most important results of the test runs."""
        faulty, others = evaluator.faulty, evaluator.others
        strict = Evaluator(self.data.strict_results)
        figures = [
            (f"{faulty['alarm'].sum()} of {len(faulty)}", "faults found by the monitor"),
            (f"{faulty['plc_flag'].sum()} of {len(faulty)}", "faults flagged by the PLC"),
            (f"{faulty['lead_s'].median():.1f} s", "median time before the PLC flag"),
            (f"{others['alarm'].sum()} of {len(others)}", "other parts flagged by the monitor"),
        ]
        tiles = "".join(
            f"<div style='flex:1;border:1px solid {Visualizer.GRID};border-radius:8px;padding:12px 14px'>"
            f"<div style='font-size:26px;font-weight:600;color:{Visualizer.INK}'>{value}</div>"
            f"<div style='font-size:13px;color:{Visualizer.MUTED}'>{label}</div></div>"
            for value, label in figures)
        note = (f"Results of the eight test runs. If an alarm counts only during the faulty part itself, "
                f"the monitor found {strict.faulty['alarm'].sum()} of {len(strict.faulty)} faults and flagged "
                f"{strict.others['alarm'].sum()} of {len(strict.others)} other parts.")
        return Div(width=self.WIDTH, text=(
            f"<div style='display:flex;gap:12px;width:{self.WIDTH}px'>{tiles}</div>"
            f"<div style='font-size:13px;color:{Visualizer.MUTED};margin-top:8px'>{note}</div>"))

    def _run_changed(self, attribute: str, old: str, new: str) -> None:
        """Offer the parts of the new run and show one of them."""
        self._fill_parts()
        self._show_part()

    def _part_changed(self, attribute: str, old: str, new: str) -> None:
        """Show the selected part."""
        self._show_part()

    def _fill_parts(self) -> None:
        """Put the parts of the selected run into the list."""
        run_id = int(self.run_select.value)
        self.part_select.options = self.data.part_options(run_id)
        self.part_select.value = str(self.data.first_part(run_id))

    def _show_part(self) -> None:
        """Update findings and timeline for the selected part."""
        run_id, part_id = int(self.run_select.value), int(self.part_select.value)
        part = self.data.part(run_id, part_id)
        flag = self.data.plc_flag(run_id, part_id)
        self.findings.text = "".join(
            f"<div style='font-size:14px;color:{Visualizer.INK};margin:2px 0'>"
            f"<b>{escape(label)}:</b> {escape(text)}</div>"
            for label, text in self.data.explain(run_id, part_id))
        self.timeline.children = [self.charts.cycle_timeline(
            self.data.part_events(run_id, part_id),
            f"Run {run_id:02d}, part {part_id}: signals from the network traffic",
            seconds=max(self.NORMAL_SECONDS, part["end_s"] - part["start_s"]),
            alarm_s=part["alarm_s"] - part["start_s"] if part["alarm"] else None,
            plc_s=flag[0] if flag else None)]


def main() -> int:
    """Load the data, start the local server and open the dashboard in the browser."""
    parser = argparse.ArgumentParser(description="Show the results of the monitor in the browser.")
    parser.add_argument("--port", type=int, default=5006, help="port of the local server")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    arguments = parser.parse_args()
    print("Running the monitor on all runs ...")
    try:
        data = DashboardData.load()
    except (MonitorError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    def open_page(document: Document) -> None:
        """Build a separate dashboard for every browser tab."""
        document.title = "Listening to the Machine"
        document.add_root(Dashboard(data).layout())

    try:
        server = Server({"/": open_page}, port=arguments.port, address="localhost")
    except OSError:
        print(f"Error: port {arguments.port} is in use. Try: python dashboard.py --port "
              f"{arguments.port + 1}", file=sys.stderr)
        return 1
    server.start()
    print(f"Dashboard: http://localhost:{arguments.port}/  (stop with Ctrl+C)")
    if not arguments.no_browser:
        server.io_loop.add_callback(server.show, "/")
    try:
        server.io_loop.start()
    except KeyboardInterrupt:
        print("Dashboard stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
