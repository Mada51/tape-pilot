"""Async SQLite connection manager using Raw SQL, WAL mode, FK enforcement, and explicit transactions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import aiosqlite

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS llm_decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        mode TEXT NOT NULL,
        symbol TEXT NOT NULL,
        detection_source TEXT NOT NULL DEFAULT '',
        detected_elapsed_sec REAL NOT NULL DEFAULT 0.0,
        trigger_type TEXT NOT NULL DEFAULT '',
        input_snapshot_json TEXT NOT NULL,
        decision_json TEXT NOT NULL,
        action TEXT NOT NULL,
        confidence REAL NOT NULL,
        reason TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        latency_ms REAL NOT NULL,
        prompt_tokens INTEGER,
        completion_tokens INTEGER,
        is_fallback INTEGER NOT NULL DEFAULT 0,
        risk_approved INTEGER NOT NULL DEFAULT 0,
        risk_reject_reason TEXT,
        context_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        internal_order_id TEXT PRIMARY KEY,
        broker_order_no TEXT,
        decision_id INTEGER REFERENCES llm_decisions(id) ON DELETE SET NULL,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        order_type TEXT NOT NULL,
        qty INTEGER NOT NULL,
        price INTEGER NOT NULL,
        filled_qty INTEGER NOT NULL DEFAULT 0,
        avg_fill_price REAL NOT NULL DEFAULT 0.0,
        expected_price INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fills (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id TEXT NOT NULL REFERENCES orders(internal_order_id) ON DELETE CASCADE,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        fill_price INTEGER NOT NULL,
        fill_qty INTEGER NOT NULL,
        expected_price INTEGER NOT NULL,
        slippage_bps REAL NOT NULL,
        fee_krw REAL NOT NULL DEFAULT 0.0,
        tax_krw REAL NOT NULL DEFAULT 0.0,
        filled_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS positions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        detection_source TEXT NOT NULL DEFAULT '',
        entry_price REAL NOT NULL,
        qty INTEGER NOT NULL,
        highest_price REAL NOT NULL,
        tp_pct REAL NOT NULL,
        sl_pct REAL NOT NULL,
        exit_price REAL,
        exit_reason TEXT,
        realized_pnl_krw REAL,
        realized_pnl_pct REAL,
        status TEXT NOT NULL DEFAULT 'OPEN',
        opened_at TEXT NOT NULL,
        closed_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS blocked_signals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        mode TEXT NOT NULL,
        symbol TEXT NOT NULL,
        detection_source TEXT NOT NULL DEFAULT '',
        block_key TEXT NOT NULL,
        block_reason TEXT NOT NULL,
        last_price INTEGER NOT NULL DEFAULT 0,
        vwap_gap_pct REAL,
        buy_ratio_10s REAL,
        exec_strength_10s REAL,
        context_json TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_decisions_created ON llm_decisions(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_decisions_symbol ON llm_decisions(symbol)",
    "CREATE INDEX IF NOT EXISTS idx_orders_symbol ON orders(symbol)",
    "CREATE INDEX IF NOT EXISTS idx_fills_order_id ON fills(order_id)",
    "CREATE INDEX IF NOT EXISTS idx_fills_filled_at ON fills(filled_at)",
    "CREATE INDEX IF NOT EXISTS idx_positions_opened_at ON positions(opened_at)",
    "CREATE INDEX IF NOT EXISTS idx_positions_source ON positions(detection_source)",
    "CREATE INDEX IF NOT EXISTS idx_blocked_signals_created ON blocked_signals(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_blocked_signals_symbol_key ON blocked_signals(symbol, block_key)",
)


class Database:
    """ORM-free aiosqlite database wrapper with explicit BEGIN/COMMIT/ROLLBACK transactions."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._tx_lock = asyncio.Lock()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected; call `await db.connect()` first")
        return self._conn

    async def connect(self) -> None:
        """Open SQLite connection with WAL mode, foreign_keys=ON, and initialize/migrate schema."""
        if self._conn is not None:
            return
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)

        # isolation_level=None disables implicit sqlite3 transactions so we issue explicit BEGIN/COMMIT/ROLLBACK
        conn = await aiosqlite.connect(str(self._db_path), isolation_level=None)
        self._conn = conn
        try:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            await conn.execute("PRAGMA busy_timeout=5000;")

            async with self.transaction() as tx:
                for ddl in _SCHEMA_STATEMENTS:
                    await tx.execute(ddl)
                await self._apply_migrations(tx)
        except BaseException:
            await self.close()
            raise

    @staticmethod
    async def _apply_migrations(tx: aiosqlite.Connection) -> None:
        """Apply idempotent backward-compatible column migrations to pre-existing DB files."""
        cursor = await tx.execute("PRAGMA table_info(llm_decisions)")
        cols = {str(row["name"]) for row in await cursor.fetchall()}
        if "context_json" not in cols:
            await tx.execute("ALTER TABLE llm_decisions ADD COLUMN context_json TEXT")

    async def close(self, *, timeout_seconds: float = 5.0) -> None:
        """Close SQLite connection and guarantee the aiosqlite worker thread exits."""
        conn = self._conn
        self._conn = None
        if conn is None:
            return
        try:
            await asyncio.wait_for(conn.close(), timeout=timeout_seconds)
        except BaseException:
            # Force-stop the non-daemon aiosqlite worker thread so process exit cannot hang
            with suppress(Exception):
                conn.stop()

    async def __aenter__(self) -> Database:
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Execute Raw SQL statements inside an explicit serialized BEGIN/COMMIT/ROLLBACK block."""
        conn = self.connection
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except Exception:
                await conn.execute("ROLLBACK")
                raise
            else:
                await conn.execute("COMMIT")
