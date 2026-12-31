"""A simple baseline: flag every cycle that is not finished in time."""

from __future__ import annotations

from machine_monitor.config import TOLERANCE_FACTOR
from machine_monitor.detection import Alarm
from machine_monitor.diagnosis import Diagnosis
from machine_monitor.exceptions import MonitorError
from machine_monitor.signals import Event


class CycleTimeBaseline:
    """Compare only the cycle time with the normal run and ignore all single steps.

    A cycle is in time only if it ends with the last step of a normal cycle before the limit, so an
    unfinished cycle raises an alarm as well.

    The limit follows the same rule as the tolerance of the monitor: the usual value plus a
    multiple of the largest deviation in the normal run. No component can be named.
    """

    def __init__(self, tolerance_factor: float = TOLERANCE_FACTOR):
        """Choose how generous the limit is."""
        if tolerance_factor <= 0:
            raise ValueError("The tolerance factor must be greater than zero")
        self.tolerance_factor = tolerance_factor
        self.last_step: str | None = None
        self.limit_ms: float | None = None

    def fit(self, cycles: list[list[Event]]) -> CycleTimeBaseline:
        """Learn the limit from normal cycles."""
        if not cycles:
            raise MonitorError("The baseline needs at least one normal cycle")
        self.last_step = cycles[0][-1].name
        durations = sorted(cycle[-1].time_ms for cycle in cycles)
        middle = len(durations) // 2
        usual = (durations[middle] + durations[-middle - 1]) / 2
        largest = max(abs(duration - usual) for duration in durations)
        self.limit_ms = usual + self.tolerance_factor * largest
        return self

    def diagnose(self, cycle: list[Event]) -> Diagnosis:
        """Raise an alarm at the moment at which the limit is passed."""
        if self.limit_ms is None:
            raise MonitorError("The baseline must learn from normal cycles first")
        if cycle[-1].name == self.last_step and cycle[-1].time_ms <= self.limit_ms:
            return Diagnosis(None, None, "Normal cycle time")
        alarm = Alarm("overdue", self.limit_ms, self.last_step, None)
        return Diagnosis(alarm, None, f"Cycle not finished after {self.limit_ms / 1000:.1f} s.")
