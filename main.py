"""Run the complete analysis and store all results.

Usage:
    python main.py
    python main.py --output my_results
    python main.py --captures path/to/original/captures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from bokeh.plotting import save
from bokeh.resources import CDN

from machine_monitor.capture import extract_captures
from machine_monitor.charts import Visualizer
from machine_monitor.config import COMPONENTS, LOG_DIR, NETWORK_DIR, NORMAL_RUN, RUN_NAMES
from machine_monitor.cycles import CycleSplitter, NormalCycleModel
from machine_monitor.database import DatabaseManager
from machine_monitor.diagnosis import build_diagnoser, diagnose_source
from machine_monitor.evaluation import Evaluator, ReferenceData
from machine_monitor.exceptions import MonitorError
from machine_monitor.learning import LearningExperiment, format_trials
from machine_monitor.plc_log import EventLogLoader
from machine_monitor.signals import load_network_events
from machine_monitor.sources import NetworkSource, PlcLogSource, compare_sources
from machine_monitor.variants import VariantStudy


def run(output: Path) -> dict[str, pd.DataFrame]:
    """Run all steps, write database, tables and charts, and return the tables."""
    output.mkdir(parents=True, exist_ok=True)
    database = DatabaseManager(f"sqlite:///{output / 'machine_monitor.sqlite'}")
    try:
        database.save("components", COMPONENTS)
        database.save("network_events", load_network_events(NETWORK_DIR))
        database.save("plc_events", EventLogLoader(LOG_DIR).load_all())
        network, log = NetworkSource(database), PlcLogSource(database)

        comparison = pd.DataFrame(
            [compare_sources(network, log, run_id) for run_id in RUN_NAMES]).set_index("run_id")
        reference = ReferenceData(database.read_plc_log(), comparison["Clock offset (ms)"] / 1000)

        cycles = {run_id: [cycle.events for cycle in CycleSplitter().split(network.events(run_id))]
                  for run_id in RUN_NAMES}
        model = NormalCycleModel().fit(cycles[NORMAL_RUN])
        database.save("normal_steps", model.as_table())

        by_source = {source.name: diagnose_source(source, build_diagnoser(source))
                     for source in (network, log)}
        database.save("diagnoses", pd.concat(by_source.values(), ignore_index=True))
        study = VariantStudy(network, reference)
        baseline, variants = study.baseline(), study.table()
    finally:
        database.close()

    monitor = Evaluator(reference.evaluate(by_source["Network"]))
    retrospective = Evaluator(reference.evaluate(by_source["Network"], retrospective=True))
    from_log = Evaluator(reference.evaluate(by_source["PLC log"]))
    lost = monitor.lost_time(model.duration_ms / 1000)
    experiment = LearningExperiment([cycle for run_id in RUN_NAMES for cycle in cycles[run_id]],
                                    by_source["Network"], model, reference)
    trials = experiment.compare(seeds=range(5))

    methods = trials | {"Cycle time baseline": pd.DataFrame([baseline.counts()])}
    measures = {name: pd.DataFrame([monitor.classification(*pair) for pair in zip(
        table["Faults detected"], table["Other parts flagged"])]).mean() for name, table in methods.items()}
    measures["PLC flag"] = pd.Series(monitor.classification(
        monitor.faulty["plc_flag"].sum(), monitor.others["plc_flag"].sum()))

    tables = {
        "source_comparison": comparison.round(1),
        "detection": pd.DataFrame(
            {"Network monitor": monitor.monitor_rates(), "Monitor with PLC log": from_log.monitor_rates(),
             "PLC flag": monitor.plc_rates()}, index=Evaluator.MEASURES),
        "detection_retrospective": pd.DataFrame(
            {"Network monitor": retrospective.monitor_rates(), "PLC flag": retrospective.plc_rates()},
            index=Evaluator.MEASURES),
        "detection_by_run": monitor.per_run(),
        "detection_by_fault_type": monitor.by_fault_type(),
        "lead_time": monitor.lead_summary().to_frame(),
        "lost_time": lost.round(1),
        "method_comparison": format_trials(methods),
        "classification_measures": pd.DataFrame(measures).T.round(0).astype(int),
        "design_variants": variants,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv")

    charts = Visualizer()
    averages = pd.DataFrame({name: table.mean() for name, table in trials.items()}).T
    figures = {
        "normal_cycle": charts.cycle_timeline(cycles[NORMAL_RUN][4], "Normal cycle: run 01, cycle 5", 24.5),
        "normal_deviations": charts.step_deviations(model.deviations, model.tolerance_ms),
        "detection_by_run": charts.detection_by_run(tables["detection_by_run"]),
        "lead_times": charts.lead_times(monitor.results),
        "lost_time": charts.lost_time(lost),
        "method_comparison": charts.method_comparison(monitor.rates_of(averages)),
    }
    for name, plot in figures.items():
        save(plot, filename=output / f"{name}.html", title=plot.title.text, resources=CDN)
    return tables


def main() -> int:
    """Read the command line, run the analysis and print the main tables."""
    parser = argparse.ArgumentParser(description="Detect machine faults from network traffic.")
    parser.add_argument("--output", type=Path, default=Path("results"), help="folder for all results")
    parser.add_argument("--captures", type=Path,
                        help="folder with the original captures; repeats the extraction")
    arguments = parser.parse_args()
    try:
        if arguments.captures:
            extract_captures(arguments.captures, NETWORK_DIR)
        tables = run(arguments.output)
    except (MonitorError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for name in ("detection", "detection_retrospective", "detection_by_run", "detection_by_fault_type",
                 "method_comparison", "classification_measures", "design_variants"):
        print(f"\n{name.replace('_', ' ').capitalize()}\n{tables[name].to_string()}")
    print(f"\nAll results are stored in '{arguments.output}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
