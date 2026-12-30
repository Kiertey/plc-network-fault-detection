"""Split events into machine cycles and learn the normal cycle."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from machine_monitor.config import TOLERANCE_FACTOR
from machine_monitor.exceptions import MonitorError
from machine_monitor.signals import Event


@dataclass(frozen=True)
class Cycle:
    """The events of one machine cycle, with times relative to its start."""

    start_ms: float
    events: list[Event]


class CycleSplitter:
    """Cut a continuous stream of events into machine cycles."""

    START, IGNORED = "YA+ on", "B1 on"

    def split(self, events: list[Event]) -> list[Cycle]:
        """Return the cycles in their order. Events before the first start are dropped."""
        cycles = []
        for event in events:
            if event.name == self.START:
                cycles.append(Cycle(event.time_ms, []))
            if cycles and event.name != self.IGNORED:
                cycles[-1].events.append(Event(event.name, event.time_ms - cycles[-1].start_ms))
        return cycles


class NormalCycleModel:
    """Order and timing of the machine steps in fault-free operation."""

    def __init__(self, tolerance_factor: float = TOLERANCE_FACTOR):
        """Choose how generous the timing tolerance is."""
        if tolerance_factor <= 0:
            raise ValueError("The tolerance factor must be greater than zero")
        self.tolerance_factor = tolerance_factor

    def fit(self, cycles: list[list[Event]]) -> NormalCycleModel:
        """Learn order, usual gaps and tolerance from normal cycles."""
        orders = {tuple(event.name for event in cycle) for cycle in cycles}
        if len(orders) != 1:
            raise MonitorError(f"Normal cycles must share one step order, found {len(orders)}")
        self.order = list(orders.pop())
        gaps = pd.DataFrame(
            [[after.time_ms - before.time_ms for before, after in zip(cycle, cycle[1:])]
             for cycle in cycles],
            columns=self.order[1:], index=range(1, len(cycles) + 1),
        )
        self.usual_gap = [0.0] + gaps.median().tolist()
        self.deviations = gaps - gaps.median()
        self.tolerance_ms = self.tolerance_factor * float(self.deviations.abs().max().max())
        self.duration_ms = float(pd.Series([cycle[-1].time_ms for cycle in cycles]).median())
        return self

    def expected_time(self, step: int, previous_ms: float) -> float:
        """Return when a step is usually due, given the time of the step before it."""
        return previous_ms + self.usual_gap[step]

    def as_table(self) -> pd.DataFrame:
        """Return the model in the layout of the database table 'normal_steps'."""
        return pd.DataFrame({
            "step": range(1, len(self.order) + 1),
            "event": self.order,
            "usual_gap_ms": self.usual_gap,
            "largest_deviation_ms": [0.0] + self.deviations.abs().max().tolist(),
        })
