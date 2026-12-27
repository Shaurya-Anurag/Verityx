import os
import sqlite3
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(os.getenv("VERITYX_DB_PATH", "./verityx.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def connect():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    try:
        yield db
        db.commit()
    finally:
        db.close()


def _columns(db, table):
    return {row["name"] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


def init_db():
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS analyses(
            id TEXT PRIMARY KEY, claim TEXT NOT NULL, status TEXT NOT NULL,
            summary TEXT NOT NULL, freshness_score INTEGER, created_at TEXT NOT NULL,
            evidence_json TEXT NOT NULL, claims_json TEXT NOT NULL,
            method TEXT NOT NULL, rationale TEXT NOT NULL
        )""")
        columns = _columns(db, "analyses")
        if "audit_json" not in columns:
            db.execute("ALTER TABLE analyses ADD COLUMN audit_json TEXT NOT NULL DEFAULT '{}'")
        if "execution_status" not in columns:
            db.execute("ALTER TABLE analyses ADD COLUMN execution_status TEXT NOT NULL DEFAULT 'completed'")
        db.execute("""CREATE TABLE IF NOT EXISTS monitors(
            id TEXT PRIMARY KEY, query TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL,
            last_checked TEXT, last_analysis_id TEXT
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses(created_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_analyses_execution_status ON analyses(execution_status)")
