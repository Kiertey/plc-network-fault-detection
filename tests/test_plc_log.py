"""Tests of the PLC log loader."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from machine_monitor.exceptions import BatchMismatchError, DatasetFormatError, UnknownEventError
from machine_monitor.plc_log import EventLogLoader
from tests.helpers import make_raw_rows


class LoaderTest(unittest.TestCase):
    """Check reading and cleaning of the event logs."""

    def load(self, repair: bool = True, **changes) -> tuple[pd.DataFrame, EventLogLoader]:
        """Write a small file and load it."""
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "pn_sensor_T2_batch03.csv"
            make_raw_rows(**changes).to_csv(file, sep=";", index=False)
            loader = EventLogLoader(Path(folder), repair)
            return loader.load_all(), loader

    def test_reads_names_and_times(self):
        """Codes become readable names and times keep their milliseconds."""
        data, _ = self.load()
        self.assertEqual(data["event"].tolist(), ["B1 on", "YA+ on"])
        self.assertEqual(data["timestamp"].diff().iloc[1], pd.Timedelta(milliseconds=1250))

    def test_repairs_wrong_run_number(self):
        """Repair mode uses the run number from the file name and reports it."""
        data, loader = self.load(batch_id=[1, 3])
        self.assertEqual(data["run_id"].tolist(), [3, 3])
        self.assertEqual(loader.repaired_rows, {"pn_sensor_T2_batch03.csv": 1})

    def test_strict_mode_rejects_wrong_run_number(self):
        """Strict mode stops at a wrong run number."""
        with self.assertRaises(BatchMismatchError):
            self.load(repair=False, batch_id=[1, 3])

    def test_unknown_event_code(self):
        """An unknown component code is rejected."""
        with self.assertRaises(UnknownEventError):
            self.load(event_id=[99, 1])

    def test_unreadable_time(self):
        """A broken time stamp is rejected."""
        with self.assertRaises(DatasetFormatError):
            self.load(ts_plc=["yesterday", "28/05/2026 10:00:00,000"])

    def test_missing_column(self):
        """A file without a required column is rejected."""
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "pn_sensor_T2_batch03.csv"
            make_raw_rows().drop(columns="edge").to_csv(file, sep=";", index=False)
            with self.assertRaises(DatasetFormatError):
                EventLogLoader(Path(folder)).load_file(file)

    def test_empty_folder(self):
        """A folder without event logs raises the standard exception."""
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            EventLogLoader(Path(folder)).load_all()
