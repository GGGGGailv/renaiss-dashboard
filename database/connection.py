from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config import DB_PATH

LOGGER = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cards (
    token_id TEXT PRIMARY KEY,
    name TEXT,
    pack_slug TEXT,
    rarity TEXT,
    image_url TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    raw_data TEXT
);

CREATE TABLE IF NOT EXISTS market_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at TEXT NOT NULL,
    total_cards INTEGER,
    listed_cards INTEGER,
    min_price REAL,
    avg_price REAL,
    median_price REAL,
    sales_24h INTEGER,
    volume_24h REAL,
    raw_data TEXT
);
CREATE INDEX IF NOT EXISTS idx_market_snapshots_time ON market_snapshots(captured_at);

CREATE TABLE IF NOT EXISTS card_price_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_id TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    price REAL,
    is_listed INTEGER,
    owner TEXT,
    pack_slug TEXT,
    source TEXT DEFAULT 'snapshot',
    raw_data TEXT,
    UNIQUE(token_id, captured_at, source),
    FOREIGN KEY(token_id) REFERENCES cards(token_id)
);
CREATE INDEX IF NOT EXISTS idx_card_price_token_time ON card_price_snapshots(token_id, captured_at);

CREATE TABLE IF NOT EXISTS card_activities (
    activity_id TEXT PRIMARY KEY,
    token_id TEXT NOT NULL,
    activity_type TEXT,
    occurred_at TEXT,
    price REAL,
    from_owner TEXT,
    to_owner TEXT,
    tx_hash TEXT,
    raw_data TEXT,
    FOREIGN KEY(token_id) REFERENCES cards(token_id)
);
CREATE INDEX IF NOT EXISTS idx_card_activities_token_time ON card_activities(token_id, occurred_at);

CREATE TABLE IF NOT EXISTS packs (
    slug TEXT PRIMARY KEY,
    name TEXT,
    card_count INTEGER,
    floor_price REAL,
    avg_price REAL,
    market_cap REAL,
    last_seen TEXT NOT NULL,
    raw_data TEXT
);
"""


class DatabaseManager:
    def __init__(self, path: Path | str = DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=10,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            yield connection
            connection.commit()
        except sqlite3.Error:
            connection.rollback()
            LOGGER.exception("SQLite operation failed")
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.session() as connection:
            connection.executescript(SCHEMA_SQL)

    def status(self) -> dict[str, object]:
        try:
            with self.session() as connection:
                connection.execute("SELECT 1").fetchone()
            return {"ok": True, "path": str(self.path), "size_bytes": self.path.stat().st_size if self.path.exists() else 0}
        except sqlite3.Error as exc:
            return {"ok": False, "path": str(self.path), "error": str(exc)}
