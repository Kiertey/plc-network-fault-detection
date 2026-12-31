"""Detect the first deviation of a cycle from the normal cycle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from machine_monitor.cycles import NormalCycleModel
from machine_monitor.signals import Event


@dataclass(frozen=True)
class Alarm:
    """The first deviation found in a cycle."""

    kind: str
    time_ms: float
    expected: str
    observed: str | None


class BaseDetector(ABC):
    """Common behaviour of all detectors: find the first alarm in a cycle."""

    def __init__(self, model: NormalCycleModel):
        """Attach the model of the normal cycle."""
        self.model = model

    def detect(self, cycle: list[Event]) -> Alarm | None:
        """Return the first alarm, or None for a normal cycle."""
        previous_ms = 0.0
        for step in range(len(self.model.order) + 1):
            expected = self.expected_event(step)
            observed = cycle[step] if step < len(cycle) else None
            alarm = self.check_step(step, previous_ms, observed)
            if alarm:
                return alarm
            if observed is None or observed.name != expected:
                return None  # the order is broken, so later steps cannot be compared
            previous_ms = observed.time_ms
        return None

    def expected_event(self, step: int) -> str:
        """Return the event of a step. A complete cycle is followed by the first step."""
        return self.model.order[step % len(self.model.order)]

    @abstractmethod
    def check_step(self, step: int, previous_ms: float, observed: Event | None) -> Alarm | None:
        """Return an alarm if this step deviates from the normal cycle."""


class SequenceDetector(BaseDetector):
    """Find skipped and unexpected steps."""

    LOOK_AHEAD = 2  # how many later steps count as a skipped step

    def __init__(self, model: NormalCycleModel, look_ahead: int = LOOK_AHEAD):
        """Attach the model and choose how many later steps are checked."""
        super().__init__(model)
        self.look_ahead = look_ahead

    def check_step(self, step: int, previous_ms: float, observed: Event | None) -> Alarm | None:
        """Compare the name of the observed event with the expected one."""
        expected = self.expected_event(step)
        if observed is None or observed.name == expected:
            return None
        if step in (0, len(self.model.order)):
            return Alarm("unexpected", observed.time_ms, expected, observed.name)
        next_steps = self.model.order[step + 1: step + 1 + self.look_ahead]
        earliest = self.model.expected_time(step, previous_ms) - self.model.tolerances_ms[step]
        skipped = (observed.name in next_steps and observed.time_ms >= earliest)
        kind = "skipped" if skipped else "unexpected"
        return Alarm(kind, observed.time_ms, expected, observed.name)


class TimingDetector(BaseDetector):
    """Find overdue and early steps."""

    def check_step(self, step: int, previous_ms: float, observed: Event | None) -> Alarm | None:
        """Compare the time of the observed event with the usual time."""
        if step in (0, len(self.model.order)):
            return None  # the time between two cycles depends on the arrival of parts
        expected = self.model.order[step]
        usual = self.model.expected_time(step, previous_ms)
        tolerance = self.model.tolerances_ms[step]
        latest = usual + tolerance
        if observed is None or observed.time_ms > latest:
            return Alarm("overdue", latest, expected, observed.name if observed else None)
        if observed.name == expected and observed.time_ms < usual - tolerance:
            return Alarm("early", observed.time_ms, expected, observed.name)
        return None
