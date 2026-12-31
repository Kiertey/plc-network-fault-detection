"""Bokeh charts in one consistent style."""

from __future__ import annotations

import pandas as pd
from bokeh.models import BoxAnnotation, ColumnDataSource, HoverTool, Label, Span
from bokeh.plotting import figure
from bokeh.transform import jitter

from machine_monitor.config import MACHINE, RUN_NAMES
from machine_monitor.signals import Event


class Visualizer:
    """Draw all Bokeh charts in one consistent style."""

    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

    def _figure(self, title: str, x_label: str, y_label: str, **options):
        """Return an empty chart with the common style."""
        settings = {"width": 860, "height": 360, "toolbar_location": "right",
                    "tools": "pan,wheel_zoom,box_zoom,reset,save"}
        plot = figure(title=title, x_axis_label=x_label, y_axis_label=y_label,
                      **(settings | options))
        plot.toolbar.active_scroll = None
        plot.toolbar.logo = None
        plot.title.text_color = self.INK
        plot.title.text_font_size = "14px"
        plot.outline_line_color = None
        plot.grid.grid_line_color = self.GRID
        plot.axis.axis_line_color = self.GRID
        plot.axis.major_tick_line_color = self.GRID
        plot.axis.minor_tick_line_color = None
        plot.axis.major_label_text_color = self.MUTED
        plot.axis.axis_label_text_color = self.MUTED
        plot.axis.axis_label_text_font_style = "normal"
        return plot

    def _place_legend(self, plot) -> None:
        """Move the legend above the chart so that it covers no data."""
        plot.add_layout(plot.legend[0], "above")
        plot.legend.orientation = "horizontal"
        plot.legend.border_line_color = None
        plot.legend.label_text_color = self.INK

    def _marker_line(self, plot, x: float, text: str, dash: str, y: float,
                     align: str = "left") -> None:
        """Add a vertical line with a text label."""
        plot.add_layout(Span(location=x, dimension="height", line_color=self.INK,
                             line_width=2, line_dash=dash))
        plot.add_layout(Label(x=x, y=y, text=text, text_color=self.INK,
                              text_font_size="12px", text_align=align,
                              x_offset=6 if align == "left" else -6,
                              background_fill_color="white", background_fill_alpha=0.9))

    @staticmethod
    def _on_periods(cycle: list[Event], end_ms: float) -> pd.DataFrame:
        """Return when each signal was on, from the start of loading to the given time."""
        periods, started = [], dict.fromkeys(MACHINE.on_at_start, 0.0)
        for event in cycle:
            if event.time_ms > end_ms:
                break
            name, state = event.name.split()
            if state == "on":
                started[name] = event.time_ms
            elif name in started:
                periods.append((name, started.pop(name), event.time_ms))
        periods += [(name, start, end_ms) for name, start in started.items()]
        table = pd.DataFrame(periods, columns=["signal", "start", "end"])
        table[["start", "end"]] /= 1000
        return table

    def cycle_timeline(self, cycle: list[Event], title: str, seconds: float,
                       alarm_s: float | None = None, plc_s: float | None = None):
        """Show which signals are on during the given time after the start of loading."""
        periods = self._on_periods(cycle, seconds * 1000)
        plot = self._figure(title, "Time since loading started (s)", "Signal", height=390,
                            y_range=list(MACHINE.chart_order[::-1]), x_range=(0, seconds))
        valve = periods["signal"].isin(MACHINE.plc_codes["valve"].values())
        for rows, color, label in ((~valve, self.BLUE, "Sensor on"), (valve, self.ORANGE, "Valve on")):
            plot.hbar(y="signal", left="start", right="end", height=0.55, color=color, name=label,
                      legend_label=label, source=ColumnDataSource(periods[rows]))
        plot.add_tools(HoverTool(tooltips=[("Signal", "@signal"), ("On from", "@start{0.00} s"),
                                           ("On until", "@end{0.00} s")]))
        if alarm_s is not None:
            # The labels point away from each other where the chart has enough room.
            side = "right" if alarm_s > 0.2 * seconds else "left"
            self._marker_line(plot, alarm_s, "Monitor alarm", "solid", 0.2, side)
        if plc_s is not None:
            side = "left" if plc_s < 0.85 * seconds else "right"
            early = alarm_s is not None and alarm_s <= 0.2 * seconds and side == "left"
            self._marker_line(plot, plc_s, "PLC fault flag", "dashed", 1.2 if early else 0.2, side)
        plot.ygrid.grid_line_color = None
        self._place_legend(plot)
        return plot

    def reveal_timeline(self, plot, cycle: list[Event], seconds: float) -> None:
        """Show a finished timeline only up to the given time, as if the machine were still running."""
        periods = self._on_periods(cycle, seconds * 1000)
        valve = periods["signal"].isin(MACHINE.plc_codes["valve"].values())
        for rows, label in ((~valve, "Sensor on"), (valve, "Valve on")):
            plot.select_one({"name": label}).data_source.data = periods[rows].to_dict("list")
        for marker in (*plot.select({"type": Span}), *plot.select({"type": Label})):
            position = marker.location if isinstance(marker, Span) else marker.x
            marker.visible = position <= seconds

    def cycle_times(self, parts: pd.DataFrame, normal_s: float):
        """Show how long the machine needed for each part, compared with a normal cycle."""
        plot = self._figure("Cycle time of each part", "Part number", "Cycle time (s)", height=360)
        for alarm, color, label in ((False, self.BLUE, "No alarm"), (True, self.ORANGE, "Alarm")):
            source = ColumnDataSource(parts[parts["alarm"] == alarm][["part_id", "cycle_s"]])
            plot.vbar(x="part_id", top="cycle_s", width=0.7, color=color, source=source, name=label,
                      legend_label=label)
        plot.line([0.4, parts["part_id"].max() + 0.6], normal_s, color=self.INK, line_width=1.5,
                  line_dash="dashed", legend_label=f"Normal cycle {normal_s:.1f} s")
        plot.add_tools(HoverTool(tooltips=[("Part", "@part_id"), ("Cycle time", "@cycle_s{0.0} s")]))
        plot.x_range.start, plot.x_range.end = 0.4, parts["part_id"].max() + 0.6
        plot.y_range.start, plot.y_range.end = 0, parts["cycle_s"].max() * 1.1
        plot.xgrid.grid_line_color = None
        self._place_legend(plot)
        return plot

    def step_deviations(self, deviations: pd.DataFrame, tolerance_ms: float):
        """Show how far each normal step differs from its usual time."""
        data = deviations.reset_index(names="cycle").melt("cycle", var_name="step", value_name="deviation")
        order = list(deviations.columns)
        plot = self._figure("Normal run: deviation of each step from its usual time",
                            "Machine step, in order", "Deviation (ms)", x_range=order, height=400)
        plot.add_layout(BoxAnnotation(bottom=-tolerance_ms, top=tolerance_ms,
                                      fill_color=self.MUTED, fill_alpha=0.08))
        plot.scatter("step", "deviation", size=8, color=self.BLUE, alpha=0.55,
                     source=ColumnDataSource(data))
        plot.add_layout(Label(x=0, y=tolerance_ms, x_units="data", y_units="data", text_color=self.INK,
                              text=f"Tolerance ±{tolerance_ms:.0f} ms (shaded)", y_offset=4,
                              text_font_size="12px"))
        plot.add_tools(HoverTool(tooltips=[("Step", "@step"), ("Cycle", "@cycle"),
                                           ("Deviation", "@deviation{0} ms")]))
        plot.y_range.start, plot.y_range.end = -tolerance_ms * 1.3, tolerance_ms * 1.3
        plot.xaxis.major_label_orientation = 0.9
        plot.xgrid.grid_line_color = None
        return plot

    def detection_by_run(self, summary: pd.DataFrame):
        """Compare the faults found by the monitor and by the PLC in each run."""
        rows = summary.index.tolist()[::-1]
        source = ColumnDataSource(summary.reset_index(names="run"))
        plot = self._figure("Faulty parts found in the test runs", "Number of parts with an injected fault",
                            "", y_range=rows, height=420, x_range=(0, summary["Faults"].max() + 1))
        for column_name, color, shift in (("Network monitor", self.BLUE, 0.19), ("PLC flag", self.ORANGE, -0.19)):
            offset = [(run, shift) for run in source.data["run"]]
            key = f"y_{column_name}"
            source.data[key] = offset
            plot.hbar(y=key, right=column_name, height=0.32, color=color, source=source,
                      legend_label=column_name)
            plot.text(x=column_name, y=key, text=column_name, x_offset=5, source=source,
                      text_baseline="middle", text_font_size="12px", text_color=self.INK)
        plot.add_tools(HoverTool(tooltips=[("Run", "@run"), ("Faults", "@Faults"),
                                           ("Network monitor", "@{Network monitor}"), ("PLC flag", "@{PLC flag}")]))
        plot.ygrid.grid_line_color = None
        self._place_legend(plot)
        return plot

    def lead_times(self, results: pd.DataFrame):
        """Show how many seconds the monitor was ahead of the PLC for each fault."""
        data = results.dropna(subset=["lead_s"])[["run", "part_id", "truth", "lead_s"]]
        runs = [name for name in RUN_NAMES.values() if name in set(data["run"])]
        plot = self._figure("Lead time of the monitor over the PLC fault flag, test runs",
                            "Seconds before the PLC flag", "", y_range=runs[::-1], height=330)
        plot.scatter("lead_s", jitter("run", 0.45, range=plot.y_range), size=11, color=self.BLUE, alpha=0.6, source=ColumnDataSource(data))
        plot.add_tools(HoverTool(tooltips=[("Part", "@part_id"), ("Faulty component", "@truth"),
                                           ("Lead time", "@lead_s{0.0} s")]))
        plot.x_range.start = -0.5
        return plot

    def growing_delay(self, delays: pd.DataFrame, tolerance_ms: float):
        """Show the delay of sensor B2 for each part of run 07."""
        plot = self._figure("Run 07: delay of the step 'B2 on' for each part",
                            "Part number", "Delay against the normal cycle (s)", height=340)
        for state, color in ((False, self.ORANGE), (True, self.BLUE)):
            rows = delays[delays["labelled"] == state]
            plot.scatter("part_id", "delay_s", size=10, color=color, source=ColumnDataSource(rows),
                         marker="circle" if state else "square",
                         legend_label="Labelled as faulty" if state else "Not labelled")
        plot.add_layout(Span(location=tolerance_ms / 1000, dimension="width",
                             line_color=self.MUTED, line_width=1))
        plot.add_layout(Label(x=1, y=tolerance_ms / 1000, y_offset=3, text_font_size="12px",
                              text=f"Alarm limit {tolerance_ms / 1000:.2f} s", text_color=self.INK))
        plot.add_tools(HoverTool(tooltips=[("Part", "@part_id"), ("Delay", "@delay_s{0.00} s")]))
        self._place_legend(plot)
        return plot

    def method_comparison(self, rates: pd.DataFrame):
        """Compare the methods by detection, location and wrongly flagged parts."""
        source = ColumnDataSource(rates.reset_index(names="method"))
        plot = self._figure("Comparison of the methods, test runs (mean of all repetitions)", "Share of parts (%)", "",
                            y_range=rates.index.tolist()[::-1], x_range=(0, 110), height=400)
        for name, color, shift in zip(rates.columns, (self.BLUE, self.ORANGE, self.AQUA), (0.27, 0.0, -0.27)):
            key = f"y {name}"
            source.data[key] = [(method, shift) for method in source.data["method"]]
            source.data[f"text {name}"] = [f"{value:.0f} %" for value in rates[name]]
            plot.hbar(y=key, right=name, height=0.24, color=color, source=source, legend_label=name)
            plot.text(x=name, y=key, text=f"text {name}", x_offset=5, source=source,
                      text_baseline="middle", text_font_size="12px", text_color=self.INK)
        plot.add_tools(HoverTool(tooltips=[("Method", "@method")] +
                                 [(name, f"@{{{name}}}{{0}} %") for name in rates.columns]))
        plot.ygrid.grid_line_color = None
        self._place_legend(plot)
        return plot

    def lost_time(self, lost: pd.DataFrame):
        """Show the production time lost to faulty parts in each run."""
        groups = ["Flagged by the PLC", "Not flagged by the PLC"]
        source = ColumnDataSource(lost.reset_index(names="run"))
        plot = self._figure("Production time lost to injected faults, test runs", "Lost time (s)", "",
                            y_range=lost.index.tolist()[::-1], height=380)
        plot.hbar_stack(groups, y="run", height=0.5, color=[self.ORANGE, self.BLUE], source=source,
                        legend_label=groups, line_color="white", line_width=2)
        plot.add_tools(HoverTool(tooltips=[("Run", "@run")] + [(name, f"@{{{name}}}{{0}} s") for name in groups]))
        plot.x_range.start = 0
        plot.ygrid.grid_line_color = None
        self._place_legend(plot)
        return plot
