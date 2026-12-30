"""Store all data and results in an SQLite database."""

from __future__ import annotations

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.exc import SQLAlchemyError

from machine_monitor.exceptions import MonitorError


class DatabaseManager:
    """Create the SQLite database and handle saving and reading."""

    def __init__(self, url: str):
        """Connect to the database and create empty tables."""
        self.engine = sa.create_engine(url)
        self.metadata = sa.MetaData()
        self._define_tables()
        try:
            self.metadata.drop_all(self.engine)
            self.metadata.create_all(self.engine)
        except SQLAlchemyError as error:
            raise MonitorError(f"The database could not be created: {error}") from error

    def _define_tables(self) -> None:
        """Describe the five tables."""
        integer, text, number = sa.Integer, sa.String, sa.Float
        sa.Table(
            "components", self.metadata,
            sa.Column("name", text, primary_key=True),
            sa.Column("kind", text, nullable=False),
            sa.Column("description", text, nullable=False),
        )
        sa.Table(
            "network_events", self.metadata,
            sa.Column("run_id", integer, primary_key=True),
            sa.Column("event_seq", integer, primary_key=True),
            sa.Column("time_s", number, nullable=False),
            sa.Column("event", text, nullable=False),
        )
        sa.Table(
            "plc_events", self.metadata,
            sa.Column("run_id", integer, primary_key=True),
            sa.Column("event_seq", integer, primary_key=True),
            sa.Column("part_id", integer, nullable=False),
            sa.Column("timestamp", sa.DateTime, nullable=False),
            sa.Column("scan_id", integer, nullable=False),
            sa.Column("event_order", integer, nullable=False),
            sa.Column("event", text, nullable=False),
            sa.Column("gemma", integer, nullable=False),
            sa.Column("anomaly", integer, nullable=False),
            sa.Column("plc_fault", integer, nullable=False),
            sa.Column("true_sensor", text, sa.ForeignKey("components.name")),
            sa.Column("true_valve", text, sa.ForeignKey("components.name")),
        )
        sa.Table(
            "normal_steps", self.metadata,
            sa.Column("step", integer, primary_key=True),
            sa.Column("event", text, nullable=False),
            sa.Column("usual_gap_ms", number, nullable=False),
            sa.Column("largest_deviation_ms", number, nullable=False),
        )
        sa.Table(
            "diagnoses", self.metadata,
            sa.Column("source", text, primary_key=True),
            sa.Column("run_id", integer, primary_key=True),
            sa.Column("cycle", integer, primary_key=True),
            sa.Column("start_s", number, nullable=False),
            sa.Column("duration_s", number, nullable=False),
            sa.Column("alarm_s", number),
            sa.Column("kind", text),
            sa.Column("component", text, sa.ForeignKey("components.name")),
            sa.Column("message", text, nullable=False),
        )

    def save(self, table: str, data: pd.DataFrame) -> int:
        """Replace the content of a table and return the number of saved rows."""
        rows = data.astype(object).where(data.notna(), None).to_dict("records")
        target = self.metadata.tables[table]
        try:
            with self.engine.begin() as connection:
                connection.execute(target.delete())
                connection.execute(target.insert(), rows)
        except SQLAlchemyError as error:
            raise MonitorError(f"Table '{table}' could not be saved: {error}") from error
        return len(rows)

    def query(self, sql: str, **parameters) -> pd.DataFrame:
        """Return the result of a SQL query as a DataFrame."""
        try:
            with self.engine.connect() as connection:
                result = connection.execute(sa.text(sql), parameters)
                return pd.DataFrame(result.all(), columns=list(result.keys()))
        except SQLAlchemyError as error:
            raise MonitorError(f"The query failed: {error}") from error

    def read_plc_log(self) -> pd.DataFrame:
        """Return the PLC log with an additional column for the time in seconds."""
        table = self.query("SELECT * FROM plc_events ORDER BY run_id, event_seq")
        table["time_s"] = (pd.to_datetime(table["timestamp"]) - pd.Timestamp(0)).dt.total_seconds()
        return table

    def close(self) -> None:
        """Release the database file."""
        self.engine.dispose()
