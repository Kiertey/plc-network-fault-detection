"""Turn payload changes into signal events."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from machine_monitor.config import MACHINE, RUN_NAMES


@dataclass(frozen=True)
class Event:
    """One signal change and its time."""

    name: str
    time_ms: float


class SignalDecoder:
    """Translate payload changes into signal events."""

    def __init__(self, layout: dict[tuple[str, int, int], str]):
        """Set the position (sender, byte, bit) of each signal."""
        self.layout = layout

    def decode(self, changes: pd.DataFrame) -> pd.DataFrame:
        """Return one row with time and event name for every signal change."""
        states, rows = {}, []
        for moment, sender, payload in changes[["time_s", "sender", "payload"]].itertuples(index=False):
            data = bytes.fromhex(payload)
            for (owner, byte, bit), name in self.layout.items():
                if owner != sender:
                    continue
                state = data[byte] >> bit & 1
                if states.get(name, state) != state:
                    rows.append((moment, f"{name} {'on' if state else 'off'}"))
                states[name] = state
        return pd.DataFrame(rows, columns=["time_s", "event"])


def load_network_events(folder: Path) -> pd.DataFrame:
    """Decode the stored payload changes of all runs."""
    decoder = SignalDecoder(MACHINE.layout)
    events = pd.concat(
        [decoder.decode(pd.read_csv(folder / f"run_{run_id:02d}.csv")).assign(run_id=run_id)
         for run_id in RUN_NAMES], ignore_index=True)
    events["event_seq"] = events.groupby("run_id").cumcount() + 1
    return events
