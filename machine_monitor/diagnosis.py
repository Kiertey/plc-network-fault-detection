"""Name the component that probably failed."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from machine_monitor.config import MACHINE, NORMAL_RUN, RUN_NAMES
from machine_monitor.cycles import CycleSplitter, NormalCycleModel
from machine_monitor.detection import Alarm, BaseDetector, SequenceDetector, TimingDetector
from machine_monitor.machine import MachineProfile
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

    def __init__(self, detectors: list[BaseDetector], machine: MachineProfile = MACHINE):
        """Set the detectors that are combined and the machine they watch."""
        self.detectors = detectors
        self.machine = machine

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
            return self.machine.moved_by.get(alarm.expected, alarm.expected.split()[0])
        return alarm.observed.split()[0]

    def _message(self, alarm: Alarm, component: str) -> str:
        """Explain an alarm in one sentence."""
        kind = self.machine.kind(component)
        reason = {
            "overdue": f"step '{alarm.expected}' did not arrive in time",
            "skipped": f"step '{alarm.expected}' was skipped, '{alarm.observed}' came instead",
            "unexpected": f"'{alarm.observed}' occurred while '{alarm.expected}' was expected",
            "early": f"step '{alarm.expected}' came too early",
        }[alarm.kind]
        return f"Check {kind} {component}: {reason} ({alarm.time_ms / 1000:.1f} s after loading started)."


def build_diagnoser(source: SignalSource, model: NormalCycleModel | None = None,
                    detector_classes: tuple = (SequenceDetector, TimingDetector)) -> FaultDiagnoser:
    """Learn the normal cycle of a source and create its diagnoser.

    Another model or other detectors can be passed to test a variant.
    """
    cycles = [cycle.events for cycle in CycleSplitter().split(source.events(NORMAL_RUN))]
    model = (model or NormalCycleModel()).fit(cycles)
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
