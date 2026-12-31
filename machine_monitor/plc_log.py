"""Read, check and clean the event logs of the PLC."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from machine_monitor.config import MACHINE
from machine_monitor.exceptions import BatchMismatchError, DatasetFormatError, UnknownEventError


class EventLogLoader:
    """Read, check and clean the DAYPSCI event logs."""

    REQUIRED_COLUMNS = (
        "event_seq", "ts_plc", "scan_id", "event_order", "event_id", "event_type",
        "edge", "part_id", "gemma", "anomaly", "fault", "FSx", "FCVx", "batch_id",
    )
    TIME_FORMAT = "%d/%m/%Y %H:%M:%S,%f"

    def __init__(self, folder: Path, repair: bool = True):
        """Set the data folder and choose between repair and strict mode."""
        self.folder = Path(folder)
        self.repair = repair
        self.repaired_rows: dict[str, int] = {}

    def load_all(self) -> pd.DataFrame:
        """Return the cleaned events of all files in the folder."""
        files = sorted(self.folder.glob("pn_*batch*.csv"))
        if not files:
            raise FileNotFoundError(f"No DAYPSCI event logs found in '{self.folder}'")
        events = pd.concat([self.load_file(file) for file in files], ignore_index=True)
        return events.sort_values(["run_id", "event_seq"], ignore_index=True)

    def load_file(self, file: Path) -> pd.DataFrame:
        """Return the cleaned events of one file."""
        raw = pd.read_csv(file, sep=";", encoding="utf-8-sig")
        missing = [name for name in self.REQUIRED_COLUMNS if name not in raw.columns]
        if missing:
            raise DatasetFormatError(f"{file.name}: missing columns {missing}")

        run_id = self._run_number(file)
        self._check_run_number(raw, run_id, file.name)
        return pd.DataFrame({
            "run_id": run_id,
            "part_id": raw["part_id"],
            "event_seq": raw["event_seq"],
            "timestamp": self._parse_time(raw["ts_plc"], file.name),
            "scan_id": raw["scan_id"],
            "event_order": raw["event_order"],
            "event": self._event_names(raw, file.name),
            "gemma": raw["gemma"],
            "anomaly": raw["anomaly"],
            "plc_fault": raw["fault"],
            "true_sensor": raw["FSx"].map(MACHINE.plc_codes["sensor"]),
            "true_valve": raw["FCVx"].map(MACHINE.plc_codes["valve"]),
        })

    @staticmethod
    def _run_number(file: Path) -> int:
        """Read the run number from a file name such as 'pn_sensor_T1_batch02.csv'."""
        try:
            return int(file.stem.split("batch")[-1])
        except ValueError as error:
            raise DatasetFormatError(f"{file.name}: no run number in the name") from error

    def _check_run_number(self, raw: pd.DataFrame, run_id: int, file_name: str) -> None:
        """Compare the run number in the rows with the file name."""
        wrong = int((raw["batch_id"] != run_id).sum())
        if wrong and not self.repair:
            raise BatchMismatchError(file_name, wrong)
        if wrong:
            self.repaired_rows[file_name] = wrong

    def _parse_time(self, values: pd.Series, file_name: str) -> pd.Series:
        """Convert the PLC time stamps to datetime values."""
        try:
            return pd.to_datetime(values, format=self.TIME_FORMAT)
        except ValueError as error:
            raise DatasetFormatError(f"{file_name}: unreadable time stamp") from error

    @staticmethod
    def _event_names(raw: pd.DataFrame, file_name: str) -> pd.Series:
        """Translate the numeric codes into names such as 'a0 on' or 'YA+ off'."""
        names = pd.Series(index=raw.index, dtype=object)
        for event_type, codes in ((1, MACHINE.plc_codes["sensor"]), (2, MACHINE.plc_codes["valve"])):
            rows = raw["event_type"] == event_type
            names[rows] = raw.loc[rows, "event_id"].map(codes)
        rows = raw["event_type"] == 3
        names[rows] = "GEMMA " + raw.loc[rows, "event_id"].astype(str)
        if names.isna().any() or not raw["edge"].isin([0, 1]).all():
            raise UnknownEventError(f"{file_name}: event code without a known component")
        return names + raw["edge"].map({1: " on", 0: " off"})
