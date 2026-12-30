"""Name the component that probably failed."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from machine_monitor.config import NORMAL_RUN, RUN_NAMES, TOLERANCE_FACTOR
from machine_monitor.cycles import CycleSplitter, NormalCycleModel
from machine_monitor.detection import Alarm, BaseDetector, SequenceDetector, TimingDetector
from machine_monitor.signals import Event
from machine_monitor.sources import SignalSource


@dataclass(frozen=True)
class Diagnosis:
    """The result for one cycle: alarm, named component and explanation."""

    alarm: Alarm | None
    component: str | None
    message: str


class FaultDiagnoser:
    """Combine the detectors and name the component that probably failed."""

    # This sensor goes off when the cylinder starts to move because of this valve.
    MOVED_BY = {"a0 off": "YA+", "a1 off": "YA-", "b0 off": "YB+",
                "b1 off": "YB-", "c0 off": "YC+", "c1 off": "YC-"}

    def __init__(self, detectors: list[BaseDetector]):
        """Set the detectors that are combined."""
        self.detectors = detectors

    def diagnose(self, cycle: list[Event]) -> Diagnosis:
        """Return the diagnosis for one cycle."""
        alarms = [alarm for detector in self.detectors if (alarm := detector.detect(cycle))]
        if not alarms:
            return Diagnosis(None, None, "Normal cycle")
        alarm = min(alarms, key=lambda item: item.time_ms)
        component = self._component(alarm)
        return Diagnosis(alarm, component, self._message(alarm, component))

    def _component(self, alarm: Alarm) -> str:
        """Apply the three rules to an alarm."""
        if alarm.kind in ("overdue", "skipped"):
            return self.MOVED_BY.get(alarm.expected, alarm.expected.split()[0])
        return alarm.observed.split()[0]

    @staticmethod
    def _message(alarm: Alarm, component: str) -> str:
        """Explain an alarm in one sentence."""
        kind = "valve" if component.startswith("Y") else "sensor"
        reason = {
            "overdue": f"step '{alarm.expected}' did not arrive in time",
            "skipped": f"step '{alarm.expected}' was skipped, '{alarm.observed}' came instead",
            "unexpected": f"'{alarm.observed}' occurred while '{alarm.expected}' was expected",
            "early": f"step '{alarm.expected}' came too early",
        }[alarm.kind]
        return f"Check {kind} {component}: {reason} ({alarm.time_ms / 1000:.1f} s after loading started)."


def build_diagnoser(source: SignalSource, factor: float = TOLERANCE_FACTOR,
                    detector_classes: tuple = (SequenceDetector, TimingDetector)) -> FaultDiagnoser:
    """Learn the normal cycle of a source and create its diagnoser."""
    cycles = [cycle.events for cycle in CycleSplitter().split(source.events(NORMAL_RUN))]
    model = NormalCycleModel(factor).fit(cycles)
    return FaultDiagnoser([detector(model) for detector in detector_classes])


def diagnose_source(source: SignalSource, diagnoser: FaultDiagnoser) -> pd.DataFrame:
    """Diagnose every cycle of all runs, in the layout of the table 'diagnoses'."""
    rows = []
    for run_id in RUN_NAMES:
        for number, cycle in enumerate(CycleSplitter().split(source.events(run_id)), start=1):
            result = diagnoser.diagnose(cycle.events)
            rows.append({
                "source": source.name, "run_id": run_id, "cycle": number,
                "start_s": cycle.start_ms / 1000, "duration_s": cycle.events[-1].time_ms / 1000,
                "alarm_s": (cycle.start_ms + result.alarm.time_ms) / 1000 if result.alarm else None,
                "kind": result.alarm.kind if result.alarm else None,
                "component": result.component, "message": result.message,
            })
    return pd.DataFrame(rows)
