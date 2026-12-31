"""Compare the diagnoses with the injected faults and the PLC flag."""

from __future__ import annotations

import math

import pandas as pd

from machine_monitor.config import DELAY_RUNS, MACHINE, RUN_NAMES, TEST_RUNS
from machine_monitor.exceptions import MonitorError
from machine_monitor.sources import NetworkSource


class ReferenceData:
    """Injected faults and PLC flags of every part, used for evaluation only."""

    PROPAGATED = 4  # dataset label for the effect of a fault in another part
    MARGIN_S = 0.05  # allows for small time differences between network and log

    def __init__(self, plc_log: pd.DataFrame, clock_offset_s: pd.Series):
        """Prepare the reference table from the PLC log."""
        parts = plc_log[plc_log["part_id"] > 0]
        self.clock_offset_s = clock_offset_s
        self.starts = parts.loc[parts["event"] == MACHINE.cycle_start, ["run_id", "part_id", "time_s"]]
        rows = []
        for (run_id, part_id), group in parts.groupby(["run_id", "part_id"]):
            marked = group[group["true_sensor"].notna() | group["true_valve"].notna()]
            injected = {*group["true_sensor"].dropna(), *group["true_valve"].dropna()}
            rows.append({
                "run_id": run_id, "part_id": part_id, "run": RUN_NAMES[run_id],
                "injected": injected, "truth": " and ".join(sorted(injected)),
                "faulty": bool(injected),
                "propagated": bool((group["anomaly"] == self.PROPAGATED).any()),
                "plc_s": group.loc[group["plc_fault"] == 1, "time_s"].min(),
                "active_from": marked["time_s"].min(), "active_to": marked["time_s"].max(),
            })
        self.parts = pd.DataFrame(rows)

    def _link_cycles(self, diagnoses: pd.DataFrame) -> pd.DataFrame:
        """Express all times in the PLC clock and find the part of every cycle."""
        table = diagnoses.copy()
        on_network = table["source"] == NetworkSource.name
        offset = table["run_id"].map(self.clock_offset_s).where(on_network, 0.0)
        for name in ("start_s", "alarm_s"):
            table[name] = table[name].astype(float) - offset
        table["end_s"] = table["start_s"] + table["duration_s"]
        table = pd.merge_asof(table.sort_values("start_s"), self.starts.sort_values("time_s"),
                              left_on="start_s", right_on="time_s", by="run_id",
                              direction="nearest", tolerance=0.1)
        if table["part_id"].isna().any():
            raise MonitorError("A cycle does not belong to any part of the PLC log")
        return table

    def cycle_labels(self, diagnoses: pd.DataFrame) -> pd.Series:
        """Return 'normal' or the faulty component of each cycle, or None if it is unclear."""
        cycles = self._link_cycles(diagnoses).merge(
            self.parts[["run_id", "part_id", "faulty", "injected"]], on=["run_id", "part_id"])
        labels = {}
        for cycle in cycles.itertuples():
            if cycle.faulty:
                label = next(iter(cycle.injected)) if len(cycle.injected) == 1 else None
            else:
                faults = self.parts[self.parts["faulty"] & (self.parts["run_id"] == cycle.run_id)]
                overlap = (faults["active_from"] <= cycle.end_s) & (faults["active_to"] >= cycle.start_s)
                label = None if overlap.any() else "normal"
            labels[(cycle.run_id, cycle.cycle)] = label
        keys = zip(diagnoses["run_id"], diagnoses["cycle"])
        return pd.Series([labels[key] for key in keys], index=diagnoses.index, dtype=object)

    def evaluate(self, diagnoses: pd.DataFrame, retrospective: bool = False) -> pd.DataFrame:
        """Return one row per part with diagnosis, true fault and PLC flag.

        The main count uses rule 1 only: alarms and PLC flags count for the part during which
        they were raised. The retrospective count adds rule 2 and gives them to the faulty part
        whose fault was active. It needs the injection periods, which nobody knows during operation.
        """
        table = self._link_cycles(diagnoses)
        spans = table.groupby(["run_id", "part_id"]).agg(start_s=("start_s", "min"), end_s=("end_s", "max"))
        alarms = table.dropna(subset=["alarm_s"]).copy()
        alarms["cycle_part"] = alarms["part_id"]
        if retrospective:
            alarms["part_id"] = [self._part_of_alarm(*row) for row in
                                 alarms[["run_id", "part_id", "alarm_s"]].itertuples(index=False)]
        first = (alarms.sort_values("alarm_s")
                 .drop_duplicates(["run_id", "part_id"])
                 [["run_id", "part_id", "cycle_part", "alarm_s", "kind", "component", "message"]])
        parts = self.parts if retrospective else self._flags_by_cycle()
        result = (parts.merge(spans.reset_index(), on=["run_id", "part_id"], validate="1:1")
                  .merge(first, on=["run_id", "part_id"], how="left", validate="1:1"))
        result["alarm"] = result["alarm_s"].notna()
        result["plc_flag"] = result["plc_s"].notna()
        result["located"] = [name in injected for name, injected in
                             zip(result["component"], result["injected"])]
        result["identified"] = [{name} == injected for name, injected in
                                zip(result["component"], result["injected"])]
        result["lead_s"] = (result["plc_s"] - result["alarm_s"]).where(result["faulty"])
        return result

    def _flags_by_cycle(self) -> pd.DataFrame:
        """Return the parts with every PLC flag moved to the part during which it was raised."""
        flags = self.parts[["run_id", "plc_s"]].dropna().sort_values("plc_s")
        flags = pd.merge_asof(flags, self.starts.sort_values("time_s"),
                              left_on="plc_s", right_on="time_s", by="run_id")
        first = flags.groupby(["run_id", "part_id"], as_index=False)["plc_s"].min()
        return self.parts.drop(columns="plc_s").merge(first, on=["run_id", "part_id"], how="left")

    def _part_of_alarm(self, run_id: int, part_id: int, alarm_s: float) -> int:
        """Return the faulty part whose fault was active, or the part of the cycle."""
        faults = self.parts[self.parts["faulty"] & (self.parts["run_id"] == run_id)]
        if part_id in set(faults["part_id"]):
            return part_id
        active = faults[(faults["active_from"] - self.MARGIN_S <= alarm_s)
                        & (alarm_s <= faults["active_to"] + self.MARGIN_S)]
        return part_id if active.empty else int(active["part_id"].iloc[0])


class Evaluator:
    """Calculate the evaluation measures from the diagnosis results."""

    MEASURES = ("Faulty parts detected", "Faulty components named",
                "Parts with every fault named", "Other parts flagged")

    def __init__(self, results: pd.DataFrame, runs: tuple[int, ...] = TEST_RUNS):
        """Select the runs and split the results into faulty and other parts."""
        self.results = results[results["run_id"].isin(runs)]
        self.faulty = self.results[self.results["faulty"]]
        self.others = self.results[~self.results["faulty"]]

    @property
    def component_total(self) -> int:
        """Return the number of injected component faults. One part can have several."""
        return int(self.faulty["injected"].map(len).sum())

    @staticmethod
    def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
        """Return the 95 % Wilson score interval of a rate."""
        if total == 0:
            raise ValueError("A rate needs at least one case")
        rate, spread = hits / total, z * z / total
        centre = (rate + spread / 2) / (1 + spread)
        half = z * math.sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
        return max(0.0, centre - half), min(1.0, centre + half)

    def _rate(self, count: int, total: int) -> str:
        """Format a rate with its count and interval."""
        low, high = self.wilson(count, total)
        return f"{count} of {total} ({count / total:.0%}, interval {low:.0%} to {high:.0%})"

    def monitor_rates(self) -> list[str]:
        """Return the measures of the monitor in the order of MEASURES."""
        return [self._rate(self.faulty["alarm"].sum(), len(self.faulty)),
                self._rate(self.faulty["located"].sum(), self.component_total),
                self._rate(self.faulty["identified"].sum(), len(self.faulty)),
                self._rate(self.others["alarm"].sum(), len(self.others))]

    def plc_rates(self) -> list[str]:
        """Return the same measures for the PLC flag."""
        return [self._rate(self.faulty["plc_flag"].sum(), len(self.faulty)), "not available", "not available",
                self._rate(self.others["plc_flag"].sum(), len(self.others))]

    def counts(self) -> dict[str, float]:
        """Return the main counts of a method, used to compare variants and methods."""
        return {"Faults detected": self.faulty["alarm"].sum(),
                "Components named": self.faulty["located"].sum(),
                "Other parts flagged": self.others["alarm"].sum(),
                "Median lead (s)": self.faulty["lead_s"].median()}

    def per_run(self) -> pd.DataFrame:
        """Return the counts for each run."""
        grouped = self.faulty.groupby("run", sort=False)
        table = pd.DataFrame({
            "Faults": grouped.size(),
            "Network monitor": grouped["alarm"].sum(),
            "PLC flag": grouped["plc_flag"].sum(),
            "Components named": grouped["located"].sum(),
            "Median lead (s)": grouped["lead_s"].median().round(1),
        })
        flagged = self.others.groupby("run", sort=False)["alarm"].sum()
        return table.join(flagged.rename("Other parts flagged"))

    def by_fault_type(self) -> pd.DataFrame:
        """Compare monitor and PLC flag separately for delays and for all other faults."""
        kind = self.faulty["run_id"].isin(DELAY_RUNS).map({True: "Delays", False: "Other faults"})
        grouped = self.faulty.groupby(kind.rename("Fault type"))
        return pd.DataFrame({"Faulty parts": grouped.size(), "Network monitor": grouped["alarm"].sum(),
                             "PLC flag": grouped["plc_flag"].sum()})

    def classification(self, detected: float, flagged: float) -> dict[str, float]:
        """Return precision, recall, F1-score and specificity in percent.

        'detected' is the number of flagged faulty parts, 'flagged' that of other flagged parts.
        """
        recall = detected / len(self.faulty)
        precision = detected / (detected + flagged) if detected + flagged else 0.0
        total = precision + recall
        measures = {"Precision": precision, "Recall": recall,
                    "F1-score": 2 * precision * recall / total if total else 0.0,
                    "Specificity": 1 - flagged / len(self.others)}
        return {name: value * 100 for name, value in measures.items()}

    def rates_of(self, counts: pd.DataFrame) -> pd.DataFrame:
        """Turn counts of several methods into percentages of the faulty and the other parts."""
        return pd.DataFrame({
            "Faults detected": counts["Faults detected"] / len(self.faulty),
            "Components named": counts["Components named"] / self.component_total,
            "Other parts flagged": counts["Other parts flagged"] / len(self.others),
        }) * 100

    def lead_summary(self) -> pd.Series:
        """Summarise the lead time over the faults that both sides found."""
        lead = self.faulty["lead_s"].dropna()
        return pd.Series({
            "Faults found by both": len(lead),
            "Monitor earlier": int((lead > 0.05).sum()),
            "Same time (within 0.05 s)": int((lead.abs() <= 0.05).sum()),
            "Monitor later": int((lead < -0.05).sum()),
            "Median lead (s)": round(lead.median(), 1),
            "Largest lead (s)": round(lead.max(), 1),
        }, name="Value")

    def lost_time(self, normal_s: float) -> pd.DataFrame:
        """Return the extra time of the faulty parts in each run, in seconds."""
        extra = (self.faulty["end_s"] - self.faulty["start_s"] - normal_s).clip(lower=0)
        flagged = self.faulty["plc_flag"]
        table = pd.DataFrame({
            "run": self.faulty["run"],
            "Flagged by the PLC": extra.where(flagged, 0.0),
            "Not flagged by the PLC": extra.where(~flagged, 0.0),
            "Time between alarm and PLC flag": self.faulty["lead_s"].clip(lower=0).fillna(0.0),
        })
        return table.groupby("run", sort=False).sum()
