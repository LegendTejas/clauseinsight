"""
Tests for the OCR columns added to the SQLite schema.

The interesting case is not a brand-new database — it's an existing one
created before OCR existed. Those users already have contracts ingested,
so the schema change has to migrate in place rather than requiring them to
delete their local data.
"""

from __future__ import annotations

import sqlite3

from src.utils.store import get_sqlite_connection


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    conn.row_factory = sqlite3.Row
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}


def _make_pre_ocr_database(path) -> None:
    """A database with exactly the schema this project had before OCR."""
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY, source_name TEXT NOT NULL,
            clause_id TEXT NOT NULL, heading TEXT, full_text TEXT,
            page_start INTEGER, page_end INTEGER, format_used TEXT,
            char_count INTEGER, embedded_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE ingestions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_name TEXT NOT NULL, total_chunks INTEGER,
            embedded INTEGER, skipped INTEGER, failed INTEGER,
            ingested_at TEXT DEFAULT (datetime('now'))
        );
        """
    )
    conn.execute(
        "INSERT INTO chunks (id, source_name, clause_id, full_text)"
        " VALUES ('old::1', 'old.pdf', 'Section 1', 'Existing ingested clause')"
    )
    conn.commit()
    conn.close()


class TestOcrColumnMigration:
    def test_adds_ocr_confidence_to_chunks(self, tmp_dir):
        db_path = tmp_dir / "legacy.db"
        _make_pre_ocr_database(db_path)

        conn = get_sqlite_connection(db_path)
        try:
            assert "ocr_confidence" in _columns(conn, "chunks")
        finally:
            conn.close()

    def test_adds_ocr_columns_to_ingestions(self, tmp_dir):
        db_path = tmp_dir / "legacy.db"
        _make_pre_ocr_database(db_path)

        conn = get_sqlite_connection(db_path)
        try:
            columns = _columns(conn, "ingestions")
            assert {"ocr_pages", "ocr_confidence"} <= columns
        finally:
            conn.close()

    def test_existing_rows_survive_and_get_null_confidence(self, tmp_dir):
        """Pre-OCR rows are text-layer chunks by definition, so NULL is correct."""
        db_path = tmp_dir / "legacy.db"
        _make_pre_ocr_database(db_path)

        conn = get_sqlite_connection(db_path)
        try:
            row = conn.execute(
                "SELECT full_text, ocr_confidence FROM chunks WHERE id = 'old::1'"
            ).fetchone()
            assert row["full_text"] == "Existing ingested clause"
            assert row["ocr_confidence"] is None
        finally:
            conn.close()

    def test_migration_is_idempotent(self, tmp_dir):
        """Opening the same database twice must not raise or duplicate columns."""
        db_path = tmp_dir / "legacy.db"
        _make_pre_ocr_database(db_path)

        for _ in range(2):
            conn = get_sqlite_connection(db_path)
            conn.close()

        conn = get_sqlite_connection(db_path)
        try:
            names = [row["name"] for row in conn.execute("PRAGMA table_info(chunks)")]
            assert names.count("ocr_confidence") == 1
        finally:
            conn.close()

    def test_fresh_database_has_ocr_columns(self, tmp_dir):
        conn = get_sqlite_connection(tmp_dir / "new.db")
        try:
            assert "ocr_confidence" in _columns(conn, "chunks")
            assert {"ocr_pages", "ocr_confidence"} <= _columns(conn, "ingestions")
        finally:
            conn.close()
