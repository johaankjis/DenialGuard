"""Single-writer replay journal with atomic champion transitions."""

import json
import sqlite3
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@contextmanager
def open_ledger(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "writer.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        connection = sqlite3.connect(directory / "replay.sqlite3")
        try:
            yield Ledger(connection)
        finally:
            connection.close()


class Ledger:
    def __init__(self, connection):
        self.db = connection
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK (id = 1), value TEXT);
            CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS pending (id TEXT PRIMARY KEY, value TEXT);
        """)

    def state(self):
        row = self.db.execute("SELECT value FROM state WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else None

    def events(self):
        return [json.loads(row[0]) for row in self.db.execute("SELECT value FROM events ORDER BY rowid")]

    def intent(self, event_id, record):
        """Persist stable event content before any remote mutation."""
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO pending VALUES (?, ?)", (event_id, canonical(record)))
        stored = self.db.execute("SELECT value FROM pending WHERE id = ?", (event_id,)).fetchone()
        if stored[0] != canonical(record):
            raise RuntimeError(f"Restart produced different event content for {event_id}")

    def commit(self, state, records):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (canonical(state),))
            for record in records:
                event_id = record["event_id"]
                self.db.execute("INSERT INTO events VALUES (?, ?)", (event_id, canonical(record)))
                self.db.execute("DELETE FROM pending WHERE id = ?", (event_id,))
