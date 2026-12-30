"""Tests of the database and the signal sources."""

import unittest

import pandas as pd

from machine_monitor.config import COMPONENTS
from machine_monitor.database import DatabaseManager
from machine_monitor.exceptions import MonitorError
from machine_monitor.signals import Event
from machine_monitor.sources import NetworkSource


class DatabaseTest(unittest.TestCase):
    """Check saving and reading with a temporary in-memory database."""

    def setUp(self):
        """Create a database with the component names."""
        self.database = DatabaseManager("sqlite://")
        self.addCleanup(self.database.close)
        self.database.save("components", COMPONENTS)

    def test_saving_twice_replaces_rows(self):
        """Saved rows are returned unchanged and are not duplicated."""
        self.database.save("components", COMPONENTS)
        saved = self.database.query("SELECT * FROM components")
        self.assertEqual(sorted(saved["name"]), sorted(COMPONENTS["name"]))

    def test_invalid_query(self):
        """Database errors are reported as MonitorError."""
        with self.assertRaises(MonitorError):
            self.database.query("SELECT * FROM missing_table")

    def test_network_source_reads_one_run(self):
        """A source returns only the requested run, in milliseconds."""
        self.database.save("network_events", pd.DataFrame(
            {"run_id": [1, 2], "event_seq": 1, "time_s": [1.5, 2.5], "event": ["a0 on", "a1 on"]}))
        self.assertEqual(NetworkSource(self.database).events(2), [Event("a1 on", 2500.0)])
