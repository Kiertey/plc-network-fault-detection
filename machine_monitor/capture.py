"""Read network captures and keep the frames whose payload changed."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from machine_monitor.config import MACHINE
from machine_monitor.exceptions import CaptureFormatError

PROFINET_TYPE = b"\x88\x92"
DATA_VALID = 0x04  # bit in the status byte near the end of each frame


class CaptureReader:
    """Read the frames of a pcapng file one after the other."""

    SECTION, INTERFACE, PACKET = 0x0A0D0D0A, 1, 6
    BYTE_ORDER_MAGIC = b"\x4d\x3c\x2b\x1a"  # little-endian file
    TIME_RESOLUTION_OPTION = 9

    def __init__(self, file: Path):
        """Remember the file; it is opened only when the frames are read."""
        self.file = Path(file)

    def frames(self) -> Iterator[tuple[float, bytes]]:
        """Yield the time in seconds and the content of each frame."""
        ticks_per_second = 10**6  # default of the file format
        for block_type, body in self._blocks():
            if block_type == self.INTERFACE:
                ticks_per_second = self._time_resolution(body)
            elif block_type == self.PACKET:
                high, low, size = struct.unpack_from("<III", body, 4)
                yield ((high << 32) | low) / ticks_per_second, body[20:20 + size]

    def _blocks(self) -> Iterator[tuple[int, bytes]]:
        """Yield the type and the content of each block."""
        with open(self.file, "rb") as stream:
            start = stream.read(12)
            if (len(start) < 12 or struct.unpack_from("<I", start)[0] != self.SECTION
                    or start[8:12] != self.BYTE_ORDER_MAGIC):
                raise CaptureFormatError(f"{self.file.name}: not a little-endian pcapng file")
            stream.seek(0)
            while header := stream.read(8):
                if len(header) < 8:
                    raise CaptureFormatError(f"{self.file.name}: the file ends inside a block")
                block_type, length = struct.unpack("<II", header)
                rest = stream.read(length - 8) if length >= 12 else b""
                if length < 12 or len(rest) < length - 8:
                    raise CaptureFormatError(f"{self.file.name}: the file ends inside a block")
                yield block_type, rest[:-4]

    def _time_resolution(self, body: bytes) -> int:
        """Return the number of time ticks per second of an interface."""
        position = 8
        while position + 4 <= len(body):
            code, size = struct.unpack_from("<HH", body, position)
            if code == self.TIME_RESOLUTION_OPTION:
                value = body[position + 4]
                return 2 ** (value & 0x7F) if value & 0x80 else 10**value
            if code == 0:
                break
            position += 4 + (size + 3) // 4 * 4
        return 10**6


def payload_changes(frames: Iterator[tuple[float, bytes]],
                    frame_id: bytes = MACHINE.cyclic_frame_id) -> tuple[pd.DataFrame, dict]:
    """Return the changed payloads and a short summary of the capture."""
    last_payload, last_time = {}, {}
    rows, frame_count, longest_gap = [], 0, 0.0
    for moment, frame in frames:
        if frame[12:14] != PROFINET_TYPE or frame[14:16] != frame_id:
            continue
        if not frame[-2] & DATA_VALID:
            continue
        sender, payload = frame[6:12], frame[16:-4]
        frame_count += 1
        longest_gap = max(longest_gap, moment - last_time.get(sender, moment))
        last_time[sender] = moment
        if last_payload.get(sender) != payload:
            last_payload[sender] = payload
            rows.append((moment, sender.hex(":"), payload.hex()))
    changes = pd.DataFrame(rows, columns=["time_s", "sender", "payload"])
    return changes, {"frames": frame_count, "changes": len(changes),
                     "longest_gap_ms": round(longest_gap * 1000, 1)}


def extract_captures(source: Path, target: Path) -> None:
    """Extract the payload changes of all original captures and store them."""
    files = sorted(Path(source).rglob("pn_*batch*.pcapng"))
    if not files:
        raise FileNotFoundError(f"No original captures found in '{source}'")
    summary = []
    for file in files:
        run_id = int(file.stem.split("batch")[-1])
        changes, numbers = payload_changes(CaptureReader(file).frames())
        changes.to_csv(target / f"run_{run_id:02d}.csv", index=False, float_format="%.6f")
        summary.append({"run_id": run_id, **numbers})
    pd.DataFrame(summary).sort_values("run_id").to_csv(target / "summary.csv", index=False)
