"""Replay the recorded runs and show the results of the monitor in a local Panel dashboard.

The layout follows the example "Model Serving Monitor" in the app gallery of Panel
(https://panel.holoviz.org/gallery/model_serving_monitor.html).

Usage:
    python dashboard.py
    python dashboard.py --port 5010
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd
import panel as pn
import param

from machine_monitor.charts import Visualizer
from machine_monitor.config import COMPONENTS, LOG_DIR, MACHINE, NETWORK_DIR, NORMAL_RUN, RUN_NAMES, TEST_RUNS
from machine_monitor.database import DatabaseManager
from machine_monitor.diagnosis import build_diagnoser, diagnose_source
from machine_monitor.evaluation import Evaluator, ReferenceData
from machine_monitor.exceptions import MonitorError
from machine_monitor.plc_log import EventLogLoader
from machine_monitor.signals import Event, load_network_events
from machine_monitor.sources import NetworkSource, PlcLogSource, compare_sources

pn.extension("tabulator", "echarts", notifications=True, sizing_mode="stretch_width")


class DashboardData:
    """Results and signal events that the dashboard displays."""

    def __init__(self, events: dict[int, list[Event]], clock_offset_s: pd.Series,
                 results: pd.DataFrame, retrospective: pd.DataFrame):
        """Store the events of each run and one row of results per part."""
        self.events = events
        self.clock_offset_s = clock_offset_s
        self.results = results
        # The retrospective results give every alarm and PLC flag to the fault that caused it.
        self.retrospective = retrospective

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
                   reference.evaluate(diagnoses, retrospective=True))

    @staticmethod
    def _row(table: pd.DataFrame, run_id: int, part_id: int) -> pd.Series:
        """Return the row of one part."""
        return table[(table["run_id"] == run_id) & (table["part_id"] == part_id)].iloc[0]

    def part(self, run_id: int, part_id: int) -> pd.Series:
        """Return the results of one part, with the alarm raised during this part."""
        return self._row(self.results, run_id, part_id)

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
        rows = self.retrospective[self.retrospective["run_id"] == run_id]
        next_start = rows.loc[rows["start_s"] > part["start_s"], "start_s"].min()
        flagged = rows[(rows["plc_s"] >= part["start_s"]) & ~(rows["plc_s"] >= next_start)]
        if flagged.empty:
            return None
        return flagged["plc_s"].iloc[0] - part["start_s"], int(flagged["part_id"].iloc[0])

    def explain(self, run_id: int, part_id: int) -> list[tuple[str, str]]:
        """Return the findings for one part as pairs of label and text."""
        part, credited = self.part(run_id, part_id), self._row(self.retrospective, run_id, part_id)
        if part["alarm"]:
            monitor = part["message"]
            table = self.retrospective
            owner = table[(table["run_id"] == run_id) & (table["cycle_part"] == part_id)
                          & (table["part_id"] != part_id)]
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
        elif credited["plc_flag"]:
            plc = "The fault flag was already raised during the part before."
        else:
            plc = "No fault flag."
        return [("Monitor", monitor), ("PLC", plc),
                ("Injected fault", part["truth"] if part["faulty"] else "None")]

    def run_table(self, run_id: int) -> pd.DataFrame:
        """Return one row per part of a run, with all times counted from the start of loading."""
        rows = self.results[self.results["run_id"] == run_id].sort_values("part_id", ignore_index=True)
        flags = [self.plc_flag(run_id, part) for part in rows["part_id"]]
        return pd.DataFrame({
            "part_id": rows["part_id"], "cycle_s": rows["end_s"] - rows["start_s"], "alarm": rows["alarm"],
            "kind": rows["kind"], "component": rows["component"], "alarm_s": rows["alarm_s"] - rows["start_s"],
            "plc_s": [flag[0] if flag else float("nan") for flag in flags],
            "truth": rows["truth"].where(rows["faulty"], "None"),
            "changes": [len(self.part_events(run_id, part)) for part in rows["part_id"]]})

    def normal_cycle_s(self) -> float:
        """Return the usual duration of a cycle in the normal run."""
        return float(self.run_table(NORMAL_RUN)["cycle_s"].median())

    def first_part(self, run_id: int) -> int:
        """Return the first part of a run with an alarm, or the first part."""
        rows = self.results[self.results["run_id"] == run_id].sort_values("part_id")
        alarms = rows[rows["alarm"]]
        return int((alarms if len(alarms) else rows)["part_id"].iloc[0])


class DashboardCharts(Visualizer):
    """The charts of the project in the colours of the dashboard."""

    BLUE, ORANGE = "#6366f1", "#f59e0b"
    TEAL, RED = "#14b8a6", "#ef4444"

    def _figure(self, title: str, x_label: str, y_label: str, **options):
        """Return an empty chart that fills the width of its card."""
        plot = super()._figure(title, x_label, y_label, **options)
        plot.sizing_mode = "stretch_width"
        plot.toolbar.autohide = True
        return plot


class Dashboard(pn.viewable.Viewer):
    """Replay a recorded run part by part and show what the monitor and the PLC report."""

    TITLE = "Listening to the Machine"
    START_RUN = 8
    TICK_MS = 250
    ALARM_KINDS = {"overdue": "Step overdue", "skipped": "Step skipped",
                   "unexpected": "Unexpected signal", "early": "Step too early"}

    running = param.Boolean(default=False, doc="Whether the replay is running.")
    restart = param.Event(doc="Replay the run from its first part.")
    run = param.Selector(default=START_RUN, objects={f"{run:02d} {name}": run for run, name in RUN_NAMES.items()})
    part = param.Integer(default=1, bounds=(1, 25), doc="The part that is shown.")
    speed = param.Selector(default=5, objects={"Real time": 1, "5 times faster": 5, "20 times faster": 20})
    second = param.Number(default=0.0, doc="Position of the replay in the current part.")

    def __init__(self, data: DashboardData, **params):
        """Build the page once. The replay only changes the content of its elements."""
        super().__init__(**params)
        self.data = data
        self.charts = DashboardCharts()
        self.normal_s = data.normal_cycle_s()
        self._callback = pn.state.add_periodic_callback(self._tick, period=self.TICK_MS, start=False)
        self._build()
        self._open_run()

    # Replay

    @param.depends("run", watch=True)
    def _open_run(self) -> None:
        """Load a run and show its first part with an alarm."""
        self.running = False
        self._table = self.data.run_table(self.run)
        self.param.part.bounds = (1, int(self._table["part_id"].max()))
        self._cycle_plot = self.charts.cycle_times(self._table, self.normal_s)
        self._cycle_pane.object = self._cycle_plot
        faulty = int((self._table["truth"] != "None").sum())
        group = "Test run" if self.run in TEST_RUNS else "Design run"
        self._run_info.param.update(title=RUN_NAMES[self.run], object=(
            f"{group} with {len(self._table)} parts. A fault was injected into {faulty} of them."))
        first = self.data.first_part(self.run)
        if self.part == first:
            self._open_part()
        else:
            self.part = first

    @param.depends("part", watch=True)
    def _open_part(self) -> None:
        """Show a part: complete while paused, from its beginning during the replay."""
        self._row = self._table[self._table["part_id"] == self.part].iloc[0]
        self._events = self.data.part_events(self.run, self.part)
        self._length_s = float(self._row[["cycle_s", "alarm_s", "plc_s"]].max())
        self._stage = None
        self._timeline = self._timeline_plot(self.part)
        self.second = 0.0 if self.running else self._length_s
        self._refresh()
        self._timeline_pane.object = self._timeline

    @param.depends("restart", watch=True)
    def _restart(self) -> None:
        """Start the replay at the first part."""
        self.running = True
        if self.part == 1:
            self._open_part()
        else:
            self.part = 1

    @param.depends("running", watch=True)
    def _toggle(self) -> None:
        """Start or pause the clock of the replay."""
        self._callback.running = self.running

    def _tick(self) -> None:
        """Move the replay forward. The waiting time between two parts is left out."""
        with pn.io.hold():
            if self.second < self._length_s:
                self.second = min(self.second + self.speed * self.TICK_MS / 1000, self._length_s)
                self._refresh()
            elif self.part < self._table["part_id"].max():
                self.part += 1
            else:
                self.running = False

    # Content

    def _timeline_plot(self, part_id: int):
        """Return the complete signal timeline of one part."""
        row = self._table[self._table["part_id"] == part_id].iloc[0]
        return self.charts.cycle_timeline(
            self.data.part_events(self.run, part_id), f"Run {self.run:02d}, part {part_id}: signals from the network traffic",
            seconds=max(self.normal_s, float(row[["cycle_s", "alarm_s", "plc_s"]].max())),
            alarm_s=row["alarm_s"] if row["alarm"] else None,
            plc_s=row["plc_s"] if pd.notna(row["plc_s"]) else None)

    def _refresh(self) -> None:
        """Show everything that is known at the current moment of the replay."""
        self.charts.reveal_timeline(self._timeline, self._events, self.second)
        alarm = bool(self._row["alarm_s"] <= self.second)
        flag = bool(self._row["plc_s"] <= self.second)
        finished = self.second >= self._length_s
        if self._stage == (alarm, flag, finished):
            return
        new_alarm = alarm and self._stage is not None and not self._stage[0]
        self._stage = (alarm, flag, finished)
        self._update_status(alarm, flag, finished)
        self._update_run(alarm, flag, finished)
        if new_alarm and self.running and pn.state.notifications:
            pn.state.notifications.warning(f"Part {self.part}: check {self._row['component']}", duration=4000)

    def _update_status(self, alarm: bool, flag: bool, finished: bool) -> None:
        """Update the status in the header, the four alarm tiles and the findings."""
        label, icon, color = "No alarm", "check_circle", "success"
        if alarm:
            label, icon, color = f"Check {self._row['component']}", "warning", "warning"
        if flag:
            label, icon, color = "PLC fault flag" + (f", check {self._row['component']}" if alarm else ""), "error", "error"
        self._status.param.update(label=label, icon=icon, color=color)
        for kind, tile in self._tiles.items():
            fires = alarm and self._row["kind"] == kind
            text = (f"{self._row['component']} after {self._row['alarm_s']:.1f} s" if fires else "No alarm")
            tile.param.update(object=text, severity="warning" if fires else "success",
                              variant="filled" if fires else "outlined")
        findings = self.data.explain(self.run, self.part)
        if not finished:
            findings = [("Monitor", findings[0][1] if alarm else "Watching the signals ..."),
                        ("PLC", findings[1][1] if flag else "No fault flag so far."),
                        ("Injected fault", "Shown when the part is finished")]
        self._findings.object = self._as_markdown(findings)

    def _update_run(self, alarm: bool, flag: bool, finished: bool) -> None:
        """Update all elements that show the parts processed so far."""
        shown = self._table[self._table["part_id"] <= self.part].copy()
        last = shown.index[-1]
        if not alarm:
            shown.loc[last, "alarm"] = False
            shown.loc[last, ["component", "alarm_s"]] = [None, float("nan")]
        if not flag:
            shown.loc[last, "plc_s"] = float("nan")
        if not finished:
            shown.loc[last, "truth"] = "..."
            shown.loc[last, "cycle_s"] = float("nan")
        done = shown if finished else shown.iloc[:-1]
        for label, rows in (("Alarm", done[done["alarm"]]), ("No alarm", done[~done["alarm"]])):
            self._cycle_plot.select_one({"name": label}).data_source.data = rows[["part_id", "cycle_s"]].to_dict("list")
        parts = done["part_id"].tolist()
        for name, values in (("cycle_s", done["cycle_s"].round(1)), ("changes", done["changes"]),
                             ("alarms", done["alarm"].cumsum())):
            self._trends[name].data = {"x": parts, "y": values.tolist()}
        self._parts.value = (shown[["part_id", "cycle_s", "component", "alarm_s", "plc_s", "truth"]]
                             .round(1).iloc[::-1].reset_index(drop=True))

    @staticmethod
    def _as_markdown(findings: list[tuple[str, str]]) -> str:
        """Return pairs of label and text as separate lines."""
        return "\n\n".join(f"**{label}:** {text}" for label, text in findings)

    def _inspect(self, event) -> None:
        """Open a window with the complete timeline of the clicked part."""
        part_id = int(self._parts.value.iloc[event.row]["part_id"])
        if part_id == self.part and not self._stage[2]:
            return  # this part is still running
        self._dialog_text.object = self._as_markdown(self.data.explain(self.run, part_id))
        self._dialog_plot.object = self._timeline_plot(part_id)
        self._dialog.param.update(title=f"Run {self.run:02d}, part {part_id}", open=True)

    # Layout

    def _build(self) -> None:
        """Create all elements of the page."""
        self._status = pn.ui.Chip(label="", size="small", margin=(0, 10))
        self._tiles = {kind: pn.ui.Alert("", title=title, margin=0, min_height=88)
                       for kind, title in self.ALARM_KINDS.items()}
        self._run_info = pn.ui.Alert("", severity="info", margin=(0, 10))
        self._timeline_pane = pn.ui.Bokeh(height=390)
        self._cycle_pane = pn.ui.Bokeh(height=360)
        self._findings = pn.ui.Markdown("", margin=(0, 16))
        self._trends = {
            "cycle_s": self._trend("Cycle time (s)", "area", self.charts.BLUE),
            "changes": self._trend("Signal changes per part", "bar", self.charts.TEAL),
            "alarms": self._trend("Alarms in this run", "step", self.charts.ORANGE),
        }
        self._parts = pn.ui.Tabulator(
            pd.DataFrame(), show_index=False, height=360, layout="fit_columns", disabled=True, selectable=False,
            titles={"part_id": "Part", "cycle_s": "Cycle time (s)", "component": "Named component",
                    "alarm_s": "Alarm after (s)", "plc_s": "PLC flag after (s)", "truth": "Injected fault"},
            stylesheets=[":host .tabulator-row { cursor: pointer; }"])
        self._parts.on_click(self._inspect)
        self._dialog_text = pn.ui.Markdown("")
        self._dialog_plot = pn.ui.Bokeh(height=390)
        self._dialog = pn.ui.Dialog(self._dialog_text, self._dialog_plot, open=False, show_close_button=True,
                                    close_on_click=True, width_option="md")
        self._page = pn.ui.Page(
            title=self.TITLE,
            header=[pn.ui.Chip(label=f"{MACHINE.name} · recorded data", icon="memory", variant="outlined",
                               size="small", margin=(0, 10),
                               sx={"color": "inherit", "borderColor": "rgba(255,255,255,0.5)"}),
                    self._status],
            sidebar=[self._sidebar()], main=[self._main()], main_width={"xs": "100%", "xl": 1680},
            theme_toggle=False,
            theme_config={"palette": {"primary": {"main": self.charts.BLUE}, "background": {"default": "#f6f7fb"}},
                          "shape": {"borderRadius": 10}})

    def _trend(self, label: str, plot_type: str, color: str):
        """Return a small card chart with the latest value."""
        return pn.ui.Trend(label=label, plot_type=plot_type, plot_color=color, height=150,
                           pos_color=Visualizer.MUTED, neg_color=Visualizer.MUTED)

    @staticmethod
    def _card(*content, **options):
        """Return a white card."""
        return pn.ui.Paper(*content, sx={"p": 1.5, "height": "100%"}, margin=0, **options)

    @staticmethod
    def _grid(elements, **size):
        """Arrange elements in a grid that adapts to the width of the window."""
        return pn.ui.Grid(*(pn.ui.Grid(element, size=size) for element in elements), container=True, spacing=2)

    def _sidebar(self):
        """Return the controls of the replay."""
        running = self.param.running.rx
        return pn.ui.Column(
            pn.ui.Row(
                pn.ui.Toggle.from_param(self.param.running, label=running.where("Pause", "Play"), description="",
                                        icon=running.where("pause", "play_arrow"), color="primary"),
                pn.ui.Button.from_param(self.param.restart, label="Restart", description="",
                                        icon="restart_alt", variant="outlined")),
            pn.ui.Divider(margin=10),
            pn.ui.Typography("Recorded run", variant="overline", margin=(0, 10)),
            pn.ui.RadioBoxGroup.from_param(self.param.run, label=""),
            self._run_info,
            pn.ui.Divider(margin=10),
            pn.ui.Typography("Replay", variant="overline", margin=(0, 10)),
            pn.ui.IntSlider.from_param(self.param.part, label="Part", description=""),
            pn.ui.Select.from_param(self.param.speed, label="Speed", description=""))

    def _results(self) -> list:
        """Return the three main results of all test runs."""
        faulty = Evaluator(self.data.results).faulty
        found, flagged, total = int(faulty["alarm"].sum()), int(faulty["plc_flag"].sum()), len(faulty)
        gauge = pn.ui.Gauge(
            value=round(100 * found / total), label="Monitor", format="{value}%", bounds=(0, 100), height=170,
            colors=[(1, self.charts.TEAL)], annulus_width=8, title_size=12,
            custom_opts={"pointer": {"width": 4}, "detail": {"fontSize": 20, "offsetCenter": [0, "60%"]},
                         "axisLabel": {"show": False}, "splitLine": {"length": 6}})
        cards = [(gauge, f"Faulty parts found, all test runs: {found} of {total}")]
        for label, value, form, note in (
                ("PLC fault flag", round(100 * flagged / total), "{value}%",
                 f"Faulty parts found, all test runs: {flagged} of {total}"),
                ("Median lead over the PLC", float(faulty["lead_s"].median()), "{value:.1f} s",
                 "All test runs: earlier detection, not prediction")):
            cards.append((pn.ui.Number(value=value, label=label, format=form, font_size="34pt", title_size="11pt",
                                       default_color=Visualizer.INK, height=170), note))
        return [pn.ui.Column(element, pn.ui.Typography(note, variant="caption", sx={"color": "text.secondary"}))
                for element, note in cards]

    def _main(self):
        """Return the main area: alarm tiles, key figures, charts and tables."""
        evaluator = Evaluator(self.data.results)
        by_run = self.charts.detection_by_run(evaluator.per_run())
        by_run.height = 360
        tabs = pn.ui.Tabs(
            ("Parts of this run", pn.ui.Column(
                pn.ui.Typography("Click a part to see its complete timeline.", variant="caption",
                                 sx={"color": "text.secondary"}, margin=(10, 0)), self._parts)),
            ("Results of all test runs", pn.ui.Markdown(self._result_text(evaluator), margin=(10, 16))),
            ("About", pn.ui.Markdown(self._about_text(), margin=(10, 16))),
            margin=0)
        return pn.ui.Column(
            self._grid(self._tiles.values(), xs=12, sm=6, lg=3),
            self._card(self._timeline_pane, self._findings),
            self._grid([self._card(element) for element in (*self._trends.values(), *self._results())],
                       xs=12, sm=6, md=4),
            self._grid([self._card(self._cycle_pane), self._card(pn.ui.Bokeh(by_run, height=360))], xs=12, lg=6),
            self._card(tabs), self._dialog,
            styles={"gap": "16px"}, margin=(10, 0))

    def _result_text(self, evaluator: Evaluator) -> str:
        """Return the results of both ways of counting as a table."""
        later = Evaluator(self.data.retrospective)
        columns = zip(Evaluator.MEASURES, evaluator.monitor_rates(), evaluator.plc_rates(),
                      later.monitor_rates(), later.plc_rates())
        rows = "\n".join("| " + " | ".join(row) + " |" for row in columns)
        return ("| | Monitor | PLC flag | Monitor, retrospective | PLC flag, retrospective |\n"
                f"|---|---|---|---|---|\n{rows}\n\n"
                "In the main count, an alarm belongs to the part during which it was raised. The retrospective count "
                "uses the known fault times to give an alarm to the fault that caused it. This is not possible "
                "during operation. The intervals are 95 % Wilson intervals.")

    def _about_text(self) -> str:
        """Return a short explanation of the page."""
        return ("This page replays recorded network traffic. It is not connected to a machine. Each alarm appears "
                "at the moment at which the monitor would have raised it, and the waiting time between two parts is "
                "left out.\n\n"
                "| Alarm | Meaning |\n|---|---|\n"
                "| Step overdue | The expected step has not arrived within its usual time plus tolerance. |\n"
                "| Step skipped | A later step arrives although the expected one has not. |\n"
                "| Unexpected signal | A signal changes that should not change at this point. |\n"
                "| Step too early | The expected step arrives too soon. |\n\n"
                "The data come from the DAYPSCI v1 dataset (https://doi.org/10.71486/2drf-1g53, CC BY 4.0).")

    def __panel__(self):
        """Return the page to Panel."""
        return self._page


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
    try:
        # A function is passed so that every browser tab receives its own dashboard.
        server = pn.serve({"/": lambda: Dashboard(data)}, port=arguments.port, address="localhost",
                          title=Dashboard.TITLE, show=not arguments.no_browser, start=False, verbose=False)
    except OSError:
        print(f"Error: port {arguments.port} is in use. Try: python dashboard.py --port "
              f"{arguments.port + 1}", file=sys.stderr)
        return 1
    server.start()
    print(f"Dashboard: http://localhost:{arguments.port}/  (stop with Ctrl+C)")
    try:
        server.io_loop.start()
    except KeyboardInterrupt:
        print("Dashboard stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
