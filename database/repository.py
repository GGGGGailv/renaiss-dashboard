from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Iterable

import pandas as pd

from database.connection import DatabaseManager
from parsers.common import ensure_iso_datetime, to_float


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


class RenaissRepository:
    def __init__(self, database: DatabaseManager) -> None:
        self.database = database

    def upsert_card(self, card: dict[str, Any], captured_at: str | None = None) -> None:
        token_id = str(card.get("token_id") or "").strip()
        if not token_id:
            return
        now = ensure_iso_datetime(captured_at) or utc_now_iso()
        with self.database.session() as connection:
            connection.execute(
                """
                INSERT INTO cards(token_id, name, pack_slug, rarity, image_url, first_seen, last_seen, raw_data)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(token_id) DO UPDATE SET
                    name=COALESCE(excluded.name, cards.name),
                    pack_slug=COALESCE(excluded.pack_slug, cards.pack_slug),
                    rarity=COALESCE(excluded.rarity, cards.rarity),
                    image_url=COALESCE(excluded.image_url, cards.image_url),
                    last_seen=excluded.last_seen,
                    raw_data=excluded.raw_data
                """,
                (
                    token_id,
                    card.get("name"),
                    card.get("pack_slug"),
                    card.get("rarity"),
                    card.get("image_url"),
                    now,
                    now,
                    json_text(card.get("raw_data", card)),
                ),
            )

    def save_marketplace(self, market: dict[str, Any], captured_at: str | None = None) -> None:
        now = ensure_iso_datetime(captured_at) or utc_now_iso()
        cards = market.get("cards") or []
        frame = pd.DataFrame(cards)
        prices = pd.to_numeric(frame.get("current_price", pd.Series(dtype=float)), errors="coerce").dropna()
        listed = frame.get("is_listed", pd.Series(dtype=bool)).fillna(False).astype(bool) if not frame.empty else pd.Series(dtype=bool)
        summary = market.get("summary") or {}
        recent_sales = market.get("recent_sales") or []
        sales_24h = summary.get("sales_24h")
        volume_24h = summary.get("volume_24h")
        if sales_24h is None:
            sales_24h = len(recent_sales)
        if volume_24h is None:
            volume_24h = sum(to_float(item.get("price")) or 0.0 for item in recent_sales)

        try:
            with self.database.session() as connection:
                for card in cards:
                    token_id = str(card.get("token_id") or "").strip()
                    if not token_id:
                        continue
                    connection.execute(
                        """
                        INSERT INTO cards(token_id, name, pack_slug, rarity, image_url, first_seen, last_seen, raw_data)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(token_id) DO UPDATE SET
                            name=COALESCE(excluded.name, cards.name), pack_slug=COALESCE(excluded.pack_slug, cards.pack_slug),
                            rarity=COALESCE(excluded.rarity, cards.rarity), image_url=COALESCE(excluded.image_url, cards.image_url),
                            last_seen=excluded.last_seen, raw_data=excluded.raw_data
                        """,
                        (
                            token_id, card.get("name"), card.get("pack_slug"), card.get("rarity"), card.get("image_url"),
                            now, now, json_text(card.get("raw_data", card)),
                        ),
                    )
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO card_price_snapshots
                        (token_id, captured_at, price, is_listed, owner, pack_slug, source, raw_data)
                        VALUES (?, ?, ?, ?, ?, ?, 'marketplace', ?)
                        """,
                        (
                            token_id, now, to_float(card.get("current_price")),
                            None if card.get("is_listed") is None else int(bool(card.get("is_listed"))),
                            card.get("owner"), card.get("pack_slug"), json_text(card.get("raw_data", card)),
                        ),
                    )

                for sale in recent_sales:
                    token_id = str(sale.get("token_id") or "").strip()
                    if not token_id:
                        continue
                    # Keep recent marketplace sales in the same de-duplicated activity store.
                    activity = {
                        "activity_id": sale.get("activity_id"),
                        "type": sale.get("type") or "sale",
                        "timestamp": sale.get("timestamp"),
                        "price": sale.get("price"),
                        "from_owner": sale.get("seller") or sale.get("from_owner"),
                        "to_owner": sale.get("buyer") or sale.get("to_owner"),
                        "tx_hash": sale.get("tx_hash"),
                        "raw_data": sale.get("raw_data", sale),
                    }
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO card_activities
                        (activity_id, token_id, activity_type, occurred_at, price, from_owner, to_owner, tx_hash, raw_data)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            self._activity_id(token_id, activity), token_id, activity.get("type"),
                            ensure_iso_datetime(activity.get("timestamp")), to_float(activity.get("price")),
                            activity.get("from_owner"), activity.get("to_owner"), activity.get("tx_hash"),
                            json_text(activity.get("raw_data", activity)),
                        ),
                    )

                connection.execute(
                    """
                    INSERT INTO market_snapshots
                    (captured_at, total_cards, listed_cards, min_price, avg_price, median_price, sales_24h, volume_24h, raw_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        int(summary.get("total_cards") or len(cards)),
                        int(summary.get("listed_cards") or int(listed.sum())),
                        float(prices.min()) if not prices.empty else None,
                        float(prices.mean()) if not prices.empty else None,
                        float(prices.median()) if not prices.empty else None,
                        int(sales_24h or 0),
                        float(volume_24h or 0),
                        json_text(market.get("raw_data", market)),
                    ),
                )
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower():
                raise RuntimeError("SQLite 数据库正被占用，请稍后重试。") from exc
            raise

    def save_card(self, card: dict[str, Any], captured_at: str | None = None) -> None:
        token_id = str(card.get("token_id") or "").strip()
        if not token_id:
            return
        now = ensure_iso_datetime(captured_at) or utc_now_iso()
        self.upsert_card(card, now)
        with self.database.session() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO card_price_snapshots
                (token_id, captured_at, price, is_listed, owner, pack_slug, source, raw_data)
                VALUES (?, ?, ?, ?, ?, ?, 'card', ?)
                """,
                (
                    token_id, now, to_float(card.get("current_price")),
                    None if card.get("is_listed") is None else int(bool(card.get("is_listed"))),
                    card.get("owner"), card.get("pack_slug"), json_text(card.get("raw_data", card)),
                ),
            )

            for row in card.get("price_history") or []:
                timestamp = ensure_iso_datetime(row.get("timestamp"))
                if timestamp and to_float(row.get("price")) is not None:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO card_price_snapshots
                        (token_id, captured_at, price, is_listed, owner, pack_slug, source, raw_data)
                        VALUES (?, ?, ?, ?, ?, ?, 'history', ?)
                        """,
                        (
                            token_id, timestamp, to_float(row.get("price")),
                            None, None, card.get("pack_slug"), json_text(row.get("raw_data", row)),
                        ),
                    )
        self.save_activities(token_id, card.get("activities") or [])

    @staticmethod
    def _activity_id(token_id: str, activity: dict[str, Any]) -> str:
        explicit = activity.get("activity_id") or activity.get("tx_hash")
        if explicit:
            return str(explicit)
        stable = "|".join(
            str(activity.get(key) or "")
            for key in ("type", "timestamp", "price", "from_owner", "to_owner")
        )
        return hashlib.sha256(f"{token_id}|{stable}".encode("utf-8")).hexdigest()

    def save_activities(self, token_id: str, activities: Iterable[dict[str, Any]]) -> int:
        inserted = 0
        with self.database.session() as connection:
            for activity in activities:
                activity_id = self._activity_id(token_id, activity)
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO card_activities
                    (activity_id, token_id, activity_type, occurred_at, price, from_owner, to_owner, tx_hash, raw_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        activity_id, token_id, activity.get("type"), ensure_iso_datetime(activity.get("timestamp")),
                        to_float(activity.get("price")), activity.get("from_owner"), activity.get("to_owner"),
                        activity.get("tx_hash"), json_text(activity.get("raw_data", activity)),
                    ),
                )
                inserted += cursor.rowcount
        return inserted

    def upsert_packs(self, packs: Iterable[dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self.database.session() as connection:
            for pack in packs:
                slug = str(pack.get("slug") or "").strip()
                if not slug:
                    continue
                connection.execute(
                    """
                    INSERT INTO packs(slug, name, card_count, floor_price, avg_price, market_cap, last_seen, raw_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(slug) DO UPDATE SET
                        name=COALESCE(excluded.name, packs.name), card_count=COALESCE(excluded.card_count, packs.card_count),
                        floor_price=COALESCE(excluded.floor_price, packs.floor_price), avg_price=COALESCE(excluded.avg_price, packs.avg_price),
                        market_cap=COALESCE(excluded.market_cap, packs.market_cap), last_seen=excluded.last_seen, raw_data=excluded.raw_data
                    """,
                    (
                        slug, pack.get("name"), pack.get("card_count"), to_float(pack.get("floor_price")),
                        to_float(pack.get("average_price")), to_float(pack.get("market_cap")), now,
                        json_text(pack.get("raw_data", pack)),
                    ),
                )

    def get_card_price_history(self, token_id: str, since: str | None = None) -> pd.DataFrame:
        query = "SELECT captured_at AS timestamp, price, source FROM card_price_snapshots WHERE token_id = ? AND price IS NOT NULL"
        params: list[Any] = [token_id]
        if since:
            query += " AND captured_at >= ?"
            params.append(ensure_iso_datetime(since) or since)
        query += " ORDER BY captured_at"
        with self.database.session() as connection:
            frame = pd.read_sql_query(query, connection, params=params)
        if not frame.empty:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
            frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
            frame = frame.dropna(subset=["timestamp", "price"]).drop_duplicates(subset=["timestamp", "source"], keep="last")
        return frame

    def get_card_activities(self, token_id: str) -> pd.DataFrame:
        with self.database.session() as connection:
            frame = pd.read_sql_query(
                """
                SELECT activity_id, activity_type AS type, occurred_at AS timestamp, price, from_owner, to_owner, tx_hash
                FROM card_activities WHERE token_id = ? ORDER BY occurred_at DESC
                """,
                connection,
                params=[token_id],
            )
        return frame

    def recent_market_snapshots(self, limit: int = 100) -> pd.DataFrame:
        with self.database.session() as connection:
            return pd.read_sql_query(
                "SELECT * FROM market_snapshots ORDER BY captured_at DESC LIMIT ?",
                connection,
                params=[int(limit)],
            )

    def table_counts(self) -> dict[str, int]:
        tables = ["cards", "market_snapshots", "card_price_snapshots", "card_activities", "packs"]
        with self.database.session() as connection:
            return {table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]) for table in tables}
