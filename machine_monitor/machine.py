"""Read the settings of one machine from a JSON file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from machine_monitor.exceptions import MachineFileError


@dataclass(frozen=True)
class MachineProfile:
    """Everything the monitor has to know about one machine."""

    name: str
    cyclic_frame_id: bytes
    cycle_start: str  # event that opens a new cycle
    ignored_events: tuple[str, ...]  # events that do not belong to the fixed order
    on_at_start: tuple[str, ...]  # signals that are on when a cycle starts
    chart_order: tuple[str, ...]
    moved_by: dict[str, str]  # event at the start of a movement -> valve that causes it
    components: pd.DataFrame  # name, kind and description
    layout: dict[tuple[str, int, int], str]  # sender, byte and bit -> component
    plc_codes: dict[str, dict[int, str]]  # kind -> code in the PLC log -> component

    @classmethod
    def load(cls, file: Path) -> MachineProfile:
        """Read and check a machine file."""
        try:
            raw = json.loads(Path(file).read_text(encoding="utf-8"))
            parts = raw["components"]
            profile = cls(
                name=raw["name"],
                cyclic_frame_id=bytes.fromhex(raw["cyclic_frame_id"]),
                cycle_start=raw["cycle_start"],
                ignored_events=tuple(raw["ignored_events"]),
                on_at_start=tuple(raw["on_at_start"]),
                chart_order=tuple(raw["chart_order"]),
                moved_by=dict(raw["moved_by"]),
                components=pd.DataFrame(parts)[["name", "kind", "description"]],
                layout={(part["sender"], part["byte"], part["bit"]): part["name"] for part in parts},
                plc_codes={kind: {part["plc_code"]: part["name"] for part in parts if part["kind"] == kind}
                           for kind in ("sensor", "valve")},
            )
        except (KeyError, TypeError, ValueError) as error:
            raise MachineFileError(f"{Path(file).name}: missing or unreadable entry ({error})") from error
        profile._check(Path(file).name)
        return profile

    def _check(self, file_name: str) -> None:
        """Make sure that all entries refer to known components and that none is defined twice."""
        names = set(self.components["name"])
        used = {event.split()[0] for event in (self.cycle_start, *self.ignored_events, *self.moved_by)}
        used |= {*self.on_at_start, *self.chart_order, *self.moved_by.values()}
        if unknown := sorted(used - names):
            raise MachineFileError(f"{file_name}: unknown components {unknown}")
        coded = sum(len(codes) for codes in self.plc_codes.values())
        if not len(names) == len(self.components) == len(self.layout) == coded:
            raise MachineFileError(f"{file_name}: a name, signal position or PLC code is used twice")

    def kind(self, component: str) -> str:
        """Return 'sensor' or 'valve'."""
        return self.components.set_index("name")["kind"][component]
