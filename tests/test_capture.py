"""Tests of the capture reader and the signal decoder."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from machine_monitor.capture import CaptureReader, payload_changes
from machine_monitor.config import MACHINE
from machine_monitor.exceptions import CaptureFormatError
from machine_monitor.signals import SignalDecoder
from tests.helpers import make_capture, make_frame


class CaptureTest(unittest.TestCase):
    """Check the capture reader and the decoder."""

    def read(self, content: bytes) -> tuple[pd.DataFrame, dict]:
        """Write the content to a file and extract its payload changes."""
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "test.pcapng"
            file.write_bytes(content)
            return payload_changes(CaptureReader(file).frames())

    def test_repeated_payloads_are_dropped(self):
        """Only changed payloads are kept, with the correct times."""
        changes, summary = self.read(make_capture(
            [(1.0, make_frame(0)), (1.001, make_frame(0)), (1.002, make_frame(1))]))
        self.assertEqual(changes["time_s"].tolist(), [1.0, 1.002])
        self.assertEqual((summary["frames"], summary["longest_gap_ms"]), (3, 1.0))

    def test_invalid_and_foreign_frames_are_ignored(self):
        """Frames without valid process data do not count."""
        other = bytes(12) + b"\x08\x00" + bytes(46)
        _, summary = self.read(make_capture([(1.0, make_frame(0)), (2.0, make_frame(1, valid=False)), (3.0, other)]))
        self.assertEqual(summary["frames"], 1)

    def test_wrong_file_type(self):
        """A file of another type is rejected."""
        with self.assertRaises(CaptureFormatError):
            self.read(b"this is not a capture file")

    def test_truncated_file(self):
        """A file that ends too early is rejected."""
        with self.assertRaises(CaptureFormatError):
            self.read(make_capture([(1.0, make_frame(0))])[:-10])

    def test_decoder_reports_changes_only(self):
        """The first payload sets the state, later ones create events."""
        changes, _ = self.read(make_capture(
            [(1.0, make_frame(0b01)), (2.0, make_frame(0b11)), (3.0, make_frame(0b10))]))
        events = SignalDecoder(MACHINE.layout).decode(changes)
        self.assertEqual(events["event"].tolist(), ["YA- on", "YA+ off"])
        self.assertEqual(events["time_s"].tolist(), [2.0, 3.0])
