"""Regression tests for SQLite connection path handling.

The web API passes the path reported by ``PRAGMA database_list`` — a plain
string — into ``get_sqlite_connection()``. That used to raise
``AttributeError: 'str' object has no attribute 'parent'`` and broke Q&A.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.utils.store import get_sqlite_connection


def test_get_sqlite_connection_accepts_string_path(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "metadata.db"

    conn = get_sqlite_connection(str(db_path))
    try:
        assert isinstance(conn, sqlite3.Connection)
        assert db_path.parent.is_dir()
        row = conn.execute("SELECT name FROM sqlite_master WHERE name = 'chunks'").fetchone()
        assert row is not None
    finally:
        conn.close()


def test_get_sqlite_connection_accepts_path_object(tmp_path: Path) -> None:
    db_path = tmp_path / "metadata.db"

    conn = get_sqlite_connection(db_path)
    try:
        assert db_path.is_file()
        row = conn.execute("SELECT name FROM sqlite_master WHERE name = 'chunks'").fetchone()
        assert row is not None
    finally:
        conn.close()
