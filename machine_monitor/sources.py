"""Read signal events from the network traffic or from the PLC log."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from machine_monitor.database import DatabaseManager
from machine_monitor.signals import Event


class SignalSource(ABC):
    """A place from which the signal events of a run can be read."""

    name: str

    def __init__(self, database: DatabaseManager):
        """Connect the source to the database."""
        self.database = database

    @abstractmethod
    def read(self, run_id: int) -> pd.DataFrame:
        """Return the columns 'time_s' and 'event' of one run in order."""

    def events(self, run_id: int) -> list[Event]:
        """Return the events of one run, with times in milliseconds."""
        table = self.read(run_id)
        return [Event(name, seconds * 1000) for name, seconds in zip(table["event"], table["time_s"])]


class NetworkSource(SignalSource):
    """Signals recovered from the network traffic."""

    name = "Network"

    def read(self, run_id: int) -> pd.DataFrame:
        """Read the decoded network events."""
        return self.database.query("SELECT time_s, event FROM network_events "
                                   "WHERE run_id = :run_id ORDER BY event_seq", run_id=run_id)


class PlcLogSource(SignalSource):
    """Signals recorded by the PLC itself."""

    name = "PLC log"

    def read(self, run_id: int) -> pd.DataFrame:
        """Read the sensor and valve events of the PLC log."""
        table = self.database.query("SELECT timestamp, event FROM plc_events WHERE run_id = :run_id "
                                    "AND event NOT LIKE 'GEMMA%' ORDER BY event_seq", run_id=run_id)
        seconds = (pd.to_datetime(table["timestamp"]) - pd.Timestamp(0)).dt.total_seconds()
        return pd.DataFrame({"time_s": seconds, "event": table["event"]})


def compare_sources(network: SignalSource, log: SignalSource, run_id: int) -> dict:
    """Compare the events of both sources for one run."""
    tables = []
    for source in (network, log):
        table = source.read(run_id)
        tables.append(table.assign(number=table.groupby("event").cumcount()))
    pairs = tables[0].merge(tables[1], on=["event", "number"], suffixes=("_network", "_log"))
    difference = (pairs["time_s_network"] - pairs["time_s_log"]) * 1000
    offset = difference.median()
    return {"run_id": run_id, "Network events": len(tables[0]), "PLC log events": len(tables[1]),
            "Matched": len(pairs), "Clock offset (ms)": offset,
            "95 % within (ms)": (difference - offset).abs().quantile(0.95),
            "Largest difference (ms)": (difference - offset).abs().max()}
