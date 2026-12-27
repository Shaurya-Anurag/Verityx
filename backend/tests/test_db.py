import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import db


class DatabaseMigrationTests(unittest.TestCase):
    def test_fresh_database_has_audit_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fresh.sqlite"
            with patch.object(db, "DB_PATH", path):
                db.init_db()
                with db.connect() as connection:
                    columns = {row["name"] for row in connection.execute("PRAGMA table_info(analyses)")}
            self.assertIn("audit_json", columns)
            self.assertIn("execution_status", columns)

    def test_existing_database_migrates_without_losing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.sqlite"
            connection = sqlite3.connect(path)
            connection.execute("""CREATE TABLE analyses(
                id TEXT PRIMARY KEY, claim TEXT NOT NULL, status TEXT NOT NULL,
                summary TEXT NOT NULL, freshness_score INTEGER, created_at TEXT NOT NULL,
                evidence_json TEXT NOT NULL, claims_json TEXT NOT NULL,
                method TEXT NOT NULL, rationale TEXT NOT NULL
            )""")
            connection.execute(
                "INSERT INTO analyses VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("legacy-id", "A sufficiently long legacy claim", "insufficient_evidence",
                 "Legacy summary", None, "2026-01-01T00:00:00+00:00", "[]", "[]",
                 "retrieval_only", "Legacy rationale"),
            )
            connection.commit()
            connection.close()
            with patch.object(db, "DB_PATH", path):
                db.init_db()
                with db.connect() as migrated:
                    row = migrated.execute("SELECT * FROM analyses WHERE id='legacy-id'").fetchone()
                    columns = {item["name"] for item in migrated.execute("PRAGMA table_info(analyses)")}
            self.assertIsNotNone(row)
            self.assertEqual(row["claim"], "A sufficiently long legacy claim")
            self.assertEqual(row["audit_json"], "{}")
            self.assertEqual(row["execution_status"], "completed")
            self.assertIn("audit_json", columns)
            self.assertIn("execution_status", columns)


if __name__ == "__main__":
    unittest.main()
