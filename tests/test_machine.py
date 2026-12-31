"""Tests of the machine file."""

import json
import tempfile
import unittest
from pathlib import Path

from machine_monitor.config import MACHINE_FILE
from machine_monitor.exceptions import MachineFileError
from machine_monitor.machine import MachineProfile


class MachineProfileTest(unittest.TestCase):
    """Check reading of the machine file and the reaction to mistakes in it."""

    def load(self, **changes) -> MachineProfile:
        """Load a copy of the machine file with some entries changed."""
        content = json.loads(MACHINE_FILE.read_text(encoding="utf-8")) | changes
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "machine.json"
            file.write_text(json.dumps(content), encoding="utf-8")
            return MachineProfile.load(file)

    def test_reads_components(self):
        """Kind, PLC code and signal position belong to the right component."""
        machine = self.load()
        self.assertEqual((machine.kind("a0"), machine.kind("YA+")), ("sensor", "valve"))
        self.assertEqual(machine.plc_codes["valve"][3], "YB+")
        self.assertEqual(machine.layout[("e0:dc:a0:97:f9:4a", 1, 7)], "B2")

    def test_unknown_component(self):
        """An entry that refers to a missing component is rejected."""
        with self.assertRaises(MachineFileError):
            self.load(cycle_start="X9 on")

    def test_missing_entry(self):
        """A component without its signal position is rejected."""
        with self.assertRaises(MachineFileError):
            self.load(components=[{"name": "a0", "kind": "sensor", "description": "", "plc_code": 1}])

    def test_double_component(self):
        """Two components at the same position are rejected."""
        parts = json.loads(MACHINE_FILE.read_text(encoding="utf-8"))["components"]
        parts[1]["bit"] = parts[0]["bit"]
        with self.assertRaises(MachineFileError):
            self.load(components=parts)
