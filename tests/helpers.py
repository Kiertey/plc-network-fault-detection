"""Small artificial files and cycles with known answers."""

import struct

import pandas as pd

from machine_monitor.capture import PROFINET_TYPE
from machine_monitor.config import MACHINE
from machine_monitor.signals import Event

NORMAL_EXAMPLE = [("YA+ on", 0), ("a0 off", 200), ("a1 on", 2000), ("YA+ off", 2000)]


def make_capture(frames: list[tuple[float, bytes]]) -> bytes:
    """Build a small pcapng file from (time, frame) pairs."""
    def block(kind: int, body: bytes) -> bytes:
        body += bytes(-len(body) % 4)
        size = struct.pack("<I", len(body) + 12)
        return struct.pack("<I", kind) + size + body + size

    section = block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    interface = block(1, struct.pack("<HHI", 1, 0, 0))
    packets = b""
    for seconds, frame in frames:
        ticks = round(seconds * 10**6)
        packets += block(6, struct.pack("<IIIII", 0, ticks >> 32, ticks & 0xFFFFFFFF,
                                        len(frame), len(frame)) + frame)
    return section + interface + packets


def make_frame(first_byte: int, valid: bool = True) -> bytes:
    """Build a PROFINET frame of the controller with one data byte."""
    controller = next(sender for (sender, _, _), name in MACHINE.layout.items() if name == "YA+")
    sender = bytes.fromhex(controller.replace(":", ""))
    status = b"\x00\x00" + (b"\x35" if valid else b"\x31") + b"\x00"
    return bytes(6) + sender + PROFINET_TYPE + MACHINE.cyclic_frame_id + bytes([first_byte]) + bytes(39) + status


def make_raw_rows(**changes) -> pd.DataFrame:
    """Return two valid raw log rows, with optional changes to single columns."""
    row = {"event_seq": [1, 2], "ts_plc": ["28/05/2026 10:00:00,000", "28/05/2026 10:00:01,250"],
           "scan_id": 1, "event_order": 1, "event_id": [7, 1], "event_type": [1, 2], "edge": 1,
           "part_id": 1, "gemma": 1, "anomaly": 0, "fault": 0, "FSx": 0, "FCVx": 0, "batch_id": 3}
    return pd.DataFrame(row | changes)


def make_cycle(*events: tuple[str, float]) -> list[Event]:
    """Build a list of events from (name, time) pairs."""
    return [Event(name, time_ms) for name, time_ms in events]
