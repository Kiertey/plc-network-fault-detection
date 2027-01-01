"""Run all tests of the fault detectors and save tables and charts.

Usage:
    python main.py             all tests, about ten minutes on four processor cores
    python main.py --quick     without the separate choice of the method, about half the time
    python main.py --models    only compare the trees with other models, about 20 minutes
    python main.py --show      print the saved results without running the tests again
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial

import pandas as pd
from bokeh.embed import file_html
from bokeh.resources import CDN

from well_monitor.ageing import false_alarms_by_age, learn_again
from well_monitor.charts import Visualizer
from well_monitor.config import DATA_DIR, DATABASE_URL, EVENTS, GROUPINGS, RESULTS_DIR
from well_monitor.database import DatabaseManager
from well_monitor.detectors import (BASIC_LIMIT, CombinedDetector, FirstVersion, OwnNormal, RecentPast,
                                     alarm_limits)
from well_monitor.evaluation import (Evaluator, KnownWellsByRecording, KnownWellsMixed, NewWells, measures,
                                     range_by_wells, rates)
from well_monitor.exceptions import WellMonitorError
from well_monitor.models import compare_models
from well_monitor.recordings import RealWells, SimulatedWells
from well_monitor.selection import fair_choice

AGAIN = "Improved, learned again"
REAL_ONLY = "Improved, real data only"


class Experiment:
    """Run every test and keep the results in the database."""

    def __init__(self, database: DatabaseManager, real: pd.DataFrame, simulated: pd.DataFrame):
        """Store the windows and save those of the real wells."""
        self.database = database
        self.real = real
        self.simulated = simulated
        self.alarms: dict[tuple[str, str], pd.Series] = {}
        self.new_wells = [NewWells(number) for number in GROUPINGS]
        database.save("events", pd.DataFrame({"event": list(EVENTS), "name": list(EVENTS.values())}))
        columns = ["well", "file", "end", "event", "state", "learn", "scored", "days"]
        database.save("windows", real[columns].rename_axis("window_id").reset_index())

    def _run(self, plan, make, windows: pd.DataFrame, detector: str) -> None:
        """Judge all windows in one test and save the judgements and the measures."""
        judged = Evaluator(windows, self.simulated).judge(plan, make)
        self.alarms[plan.name, detector] = judged["alarm"]
        run = {"run_id": len(self.alarms), "test": plan.name, "detector": detector}
        scored = self.real["scored"] & ~windows["learn"]  # never score a window that was used for learning
        self.database.save("results", pd.DataFrame([run | measures(judged["alarm"], self.real, scored)]))
        self.database.save("judgements",
                           judged.assign(run_id=run["run_id"]).rename_axis("window_id").reset_index())

    def compare_versions(self) -> None:
        """Test the first and the improved version on new wells and on known wells."""
        for plan in [*self.new_wells, KnownWellsMixed(), KnownWellsByRecording()]:
            for make in (FirstVersion, CombinedDetector):
                self._run(plan, make, self.real, make.name)
            print(f"  {plan.name}: done", flush=True)

    def mean_rates(self, detector: str, where: pd.Series | None = None) -> pd.Series:
        """Return the rates per event and well on new wells, averaged over the groupings."""
        tables = [rates(self.alarms[plan.name, detector], self.real, where) for plan in self.new_wells]
        return sum(tables) / len(tables)

    def mean_alarm(self, detector: str) -> pd.Series:
        """Return for every window the share of groupings in which it raises an alarm."""
        return pd.concat([self.alarms[plan.name, detector].astype(float) for plan in self.new_wells], axis=1).mean(axis=1)

    def analyse_events(self) -> None:
        """Save which share of every fault type is found on new wells."""
        before, after = self.mean_rates(FirstVersion.name)[True], self.mean_rates(CombinedDetector.name)[True]
        self.database.save("found_by_event", pd.DataFrame({
            "first_version": before.groupby("event").mean(), "improved": after.groupby("event").mean(),
            "wells": after.groupby("event").size()}).reset_index())

    def analyse_steps(self) -> pd.DataFrame:
        """Return the results on new wells while the improvements are added one after the other."""
        rows = {"Plain values (first version)": [], "Recent past": [], "+ second detector": [],
                "+ own alarm limit": [], "+ simulated recordings (improved version)": []}
        for plan in self.new_wells:
            evaluator = Evaluator(self.real, self.simulated)
            recent, own = (evaluator.probabilities(plan, partial(kind, use_simulated=False))
                           for kind in (RecentPast, OwnNormal))
            both = (recent + own) / 2
            self.alarms[plan.name, REAL_ONLY] = both > alarm_limits(both, self.real["well"], self.real["learn"])
            alarms = [self.alarms[plan.name, FirstVersion.name], recent > BASIC_LIMIT, both > BASIC_LIMIT,
                      self.alarms[plan.name, REAL_ONLY], self.alarms[plan.name, CombinedDetector.name]]
            for row, alarm in zip(rows.values(), alarms):
                row.append(measures(alarm, self.real))
        table = pd.DataFrame({name: pd.DataFrame(row).mean() for name, row in rows.items()}).T
        return table.rename_axis("step").reset_index()

    def analyse_ageing(self) -> pd.DataFrame:
        """Save false alarms by age, test learning again, and compare both on the same windows."""
        self.database.save("false_alarms_by_age",
                           false_alarms_by_age(self.real, self.mean_alarm(CombinedDetector.name)))
        again = learn_again(self.real)
        for plan in self.new_wells:
            self._run(plan, CombinedDetector, again, AGAIN)
        same = self.real["scored"] & ~again["learn"]
        rows = {name: pd.DataFrame([measures(self.alarms[plan.name, detector], self.real, same)
                                    for plan in self.new_wells]).mean()
                for name, detector in (("Learned once", CombinedDetector.name), ("Learned again", AGAIN))}
        by_well = pd.DataFrame({
            name: self.mean_rates(detector, same)[False].groupby("well").mean().rsub(1)
            for name, detector in (("once", CombinedDetector.name), ("again", AGAIN))}).reset_index()
        by_well.to_csv(RESULTS_DIR / "false_alarms_by_well.csv", index=False)
        return pd.DataFrame(rows).T.rename_axis("detector").reset_index()

    def ranges(self) -> pd.DataFrame:
        """Return the 95 % ranges of score and gain if other wells had been drawn."""
        improved = self.mean_rates(CombinedDetector.name)
        found = range_by_wells(self.mean_rates(FirstVersion.name), improved)
        found["gain by simulated recordings"] = range_by_wells(self.mean_rates(REAL_ONLY), improved)["gain"]
        return pd.DataFrame(found, index=["lower", "upper"]).T.rename_axis("value").reset_index()


def export(database: DatabaseManager) -> None:
    """Write the main tables as CSV and the charts as HTML files."""
    charts = Visualizer()
    tables = {name: database.query(f"SELECT * FROM {name}")
              for name in ("results", "found_by_event", "false_alarms_by_age", "fair_choice")}
    for name, table in tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    by_well = pd.read_csv(RESULTS_DIR / "false_alarms_by_well.csv")
    plots = {"scores_by_test": charts.scores_by_test(tables["results"]),
             "found_by_event": charts.found_by_event(tables["found_by_event"]),
             "false_alarms_by_age": charts.false_alarms_by_age(tables["false_alarms_by_age"]),
             "false_alarms_by_well": charts.false_alarms_by_well(by_well)}
    for name, plot in plots.items():
        (RESULTS_DIR / f"{name}.html").write_text(file_html(plot, CDN, name), encoding="utf-8")


def show() -> None:
    """Print the saved tables."""
    results = pd.read_csv(RESULTS_DIR / "results.csv")
    results["test"] = results["test"].str.replace(r", grouping \d", "", regex=True)
    print("\nMean results (new wells: mean of five groupings)")
    print(results.drop(columns="run_id").groupby(["test", "detector"]).mean().round(3).to_string())
    for name, title in (("steps", "New wells, improvements added one after the other"),
                        ("found_by_event", "Fault windows found on new wells"),
                        ("ranges", "95 % ranges if other wells had been drawn"),
                        ("false_alarms_by_age", "False alarms by time since learning"),
                        ("learning_again", "Learned once and learned again, same windows"),
                        ("fair_choice", "Method chosen on the training wells only"),
                        ("models", "New wells, improved version with other models")):
        print(f"\n{title}\n{pd.read_csv(RESULTS_DIR / f'{name}.csv').round(3).to_string(index=False)}")


def main() -> int:
    """Run the tests, save everything, and print the tables."""
    parser = argparse.ArgumentParser(description="Test fault detectors on offshore oil wells.")
    parser.add_argument("--quick", action="store_true", help="leave out the separate choice of the method")
    parser.add_argument("--models", action="store_true", help="only compare the trees with other models")
    parser.add_argument("--show", action="store_true", help="only print the saved results")
    arguments = parser.parse_args()
    database = None
    try:
        if not arguments.show:
            begin = time.perf_counter()
            RESULTS_DIR.mkdir(exist_ok=True)
            print("Reading the recordings ...", flush=True)
            real, simulated = RealWells(DATA_DIR).windows(), SimulatedWells(DATA_DIR).windows()
            print(f"  {len(real):,} windows of {real['well'].nunique()} real wells, {real['learn'].sum():,} for "
                  f"learning, {real['scored'].sum():,} scored; {len(simulated):,} simulated windows")
            if arguments.models:
                print("Comparing the models ...", flush=True)
                compare_models(real, simulated).to_csv(RESULTS_DIR / "models.csv", index=False)
                print(f"Finished after {(time.perf_counter() - begin) / 60:.1f} minutes")
                show()
                return 0
            database = DatabaseManager(DATABASE_URL, create=True)
            experiment = Experiment(database, real, simulated)
            print("Comparing both versions ...", flush=True)
            experiment.compare_versions()
            experiment.analyse_events()
            print("Adding the improvements one by one ...", flush=True)
            experiment.analyse_steps().to_csv(RESULTS_DIR / "steps.csv", index=False)
            experiment.ranges().to_csv(RESULTS_DIR / "ranges.csv", index=False)
            print("Testing the ageing ...", flush=True)
            experiment.analyse_ageing().to_csv(RESULTS_DIR / "learning_again.csv", index=False)
            if not arguments.quick:
                print("Choosing the method on training wells only ...", flush=True)
                choice, reached = fair_choice(real, simulated)
                database.save("fair_choice", choice.assign(score_on_test_wells=reached))
            export(database)
            database.compact()
            print(f"Finished after {(time.perf_counter() - begin) / 60:.1f} minutes")
        show()
    except (WellMonitorError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if database:
            database.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
