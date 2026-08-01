"""Tiny idempotent schema migrator.

`Base.metadata.create_all` creates *new* tables (e.g. audit_log) but never adds
columns to a table that already exists. The `notices` table predates the
lifecycle fields (feature 3), so we add any missing columns here with plain
`ALTER TABLE ADD COLUMN`, which SQLite supports. Safe to run on every startup.
"""
from __future__ import annotations

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

# table -> {column: SQL type} that must exist. Only additive changes.
_REQUIRED: dict[str, dict[str, str]] = {
    "notices": {
        "sla_days": "INTEGER",
        "served_at": "DATETIME",
        "response_due": "DATETIME",
        "responded_at": "DATETIME",
        "closed_at": "DATETIME",
        "outcome": "VARCHAR",
    },
}


def run(engine: Engine) -> None:
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, columns in _REQUIRED.items():
            if table not in existing_tables:
                continue  # create_all will build it fresh with all columns
            have = {c["name"] for c in inspector.get_columns(table)}
            for col, coltype in columns.items():
                if col not in have:
                    conn.execute(text(f'ALTER TABLE {table} ADD COLUMN {col} {coltype}'))
