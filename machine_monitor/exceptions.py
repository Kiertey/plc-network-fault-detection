"""Exceptions that are specific to this package."""


class MonitorError(Exception):
    """Parent class of all errors raised by this package."""


class CaptureFormatError(MonitorError):
    """Raised when a file is not a readable pcapng capture."""


class DatasetFormatError(MonitorError):
    """Raised when an event log lacks columns or contains unreadable values."""


class BatchMismatchError(MonitorError):
    """Raised when the run number in the rows differs from the file name."""

    def __init__(self, file_name: str, row_count: int):
        """Store the affected file and the number of wrong rows."""
        self.file_name = file_name
        self.row_count = row_count
        super().__init__(f"{file_name}: {row_count} rows carry a wrong run number")


class MachineFileError(MonitorError):
    """Raised when a machine file is incomplete or contradicts itself."""


class UnknownEventError(MonitorError):
    """Raised when an event code does not belong to a known component."""
