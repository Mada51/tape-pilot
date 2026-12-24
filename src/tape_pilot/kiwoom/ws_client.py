"""Async Kiwoom WebSocket client multiplexing market data (0B/0D/00/04) and condition search."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import Awaitable, Callable, Iterable
from contextlib import suppress
from typing import Any

import websockets

from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.exceptions import (
    KiwoomWebSocketError,
    ReadOnlyClientError,
    UnsupportedExchangeError,
)
from tape_pilot.kiwoom.schemas import (
    KIWOOM_CONDITION_EXCHANGE_KRX,
    MAX_ACTIVE_CONDITIONS,
    WS_ACCOUNT_TR_TYPES,
    WS_TR_BALANCE,
    WS_TR_CONDITION,
    WS_TR_ORDER_FILL,
    WS_TR_ORDERBOOK,
    WS_TR_TRADE,
    build_ws_condition_clear_frame,
    build_ws_condition_list_frame,
    build_ws_condition_req_frame,
    build_ws_login_frame,
    build_ws_register_frame,
    build_ws_remove_frame,
    is_success_return_code,
    normalize_symbol,
    parse_ws_balance,
    parse_ws_condition_initial_matches,
    parse_ws_condition_list,
    parse_ws_condition_realtime,
    parse_ws_fill,
    parse_ws_orderbook,
    parse_ws_trade_tick,
)
from tape_pilot.models.market import ConditionEvent, OrderbookSnapshot, TradeTick
from tape_pilot.models.order import BalanceEvent, FillEvent

logger = logging.getLogger(__name__)

TradeHandler = Callable[[TradeTick], Awaitable[None]]
OrderbookHandler = Callable[[OrderbookSnapshot], Awaitable[None]]
FillHandler = Callable[[FillEvent], Awaitable[None]]
BalanceHandler = Callable[[BalanceEvent], Awaitable[None]]
ConditionHandler = Callable[[ConditionEvent], Awaitable[None]]
RawMarketFrameHandler = Callable[[str, str, dict[str, Any]], Awaitable[None]]


class KiwoomWSClient:
    """Single-session Kiwoom WebSocket client for market streams and real-time condition search.

    Protocol guarantees:
    - Single WS session multiplexes 0B/0D/00/04 AND CNSRLST/CNSRREQ/CNSRCLR/REAL(02)
    - Sends REG / CNSR frames ONLY after LOGIN response confirms return_code == 0 (or "0")
    - Echoes server PING messages verbatim immediately
    - Subscribes account streams (00, 04) with item=[""]
    - Resolves condition names to seq via CNSRLST and enforces KRX ("K") & max 10 conditions
    - Normalizes all symbols via normalize_symbol()
    - Diff-based watchlist updates (REMOVE old before REG new)
    - Exponential backoff reconnect restores 00/04, 0B/0D, AND active CNSRREQ conditions
    """

    def __init__(
        self,
        *,
        ws_url: str,
        auth: KiwoomAuthManager,
        read_only: bool = False,
        reconnect_base_seconds: float = 1.0,
        reconnect_max_seconds: float = 30.0,
        ping_interval_seconds: float = 20.0,
        login_timeout_seconds: float = 10.0,
        condition_timeout_seconds: float = 10.0,
        max_active_conditions: int = MAX_ACTIVE_CONDITIONS,
        connect_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if not (1 <= max_active_conditions <= MAX_ACTIVE_CONDITIONS):
            raise ValueError(f"max_active_conditions must be in [1, {MAX_ACTIVE_CONDITIONS}]")

        self._ws_url = ws_url
        self._auth = auth
        self._read_only = read_only
        self._reconnect_base = reconnect_base_seconds
        self._reconnect_max = reconnect_max_seconds
        self._ping_interval = ping_interval_seconds
        self._login_timeout = login_timeout_seconds
        self._condition_timeout = condition_timeout_seconds
        self._max_active_conditions = max_active_conditions
        self._connect_fn = connect_fn or websockets.connect
        self._sleep = sleep_fn
        self._jitter = jitter_fn

        self._symbol_subs: dict[str, set[str]] = {
            WS_TR_TRADE: set(),
            WS_TR_ORDERBOOK: set(),
        }
        self._account_streams: set[str] = set()

        # Condition search state (persisted by name so shifted seq numbers self-heal on reconnect)
        self._condition_name_to_seq: dict[str, str] = {}
        self._condition_seq_to_name: dict[str, str] = {}
        self._active_condition_names: dict[str, str] = {}  # {condition_name: stex_tp}

        self._cnsrlst_lock = asyncio.Lock()
        self._cnsrreq_lock = asyncio.Lock()
        self._pending_cnsrlst: asyncio.Future[dict[str, str]] | None = None
        self._pending_cnsrreq: tuple[str, str, asyncio.Future[list[ConditionEvent]]] | None = None

        self._trade_handlers: list[TradeHandler] = []
        self._orderbook_handlers: list[OrderbookHandler] = []
        self._fill_handlers: list[FillHandler] = []
        self._balance_handlers: list[BalanceHandler] = []
        self._condition_handlers: list[ConditionHandler] = []
        self._raw_market_handlers: list[RawMarketFrameHandler] = []

        self._ws: Any = None
        self._logged_in = False
        self._send_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self._runner_task: asyncio.Task[None] | None = None
        self._reconnect_count = 0

    @property
    def ws_url(self) -> str:
        return self._ws_url

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def is_connected(self) -> bool:
        return self._connected_event.is_set() and self._logged_in

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    @property
    def condition_map(self) -> dict[str, str]:
        """Return a copy of the latest `{condition_name: seq}` table from CNSRLST."""
        return dict(self._condition_name_to_seq)

    @property
    def active_condition_names(self) -> set[str]:
        """Return currently registered real-time condition names."""
        return set(self._active_condition_names.keys())

    def get_subscribed_symbols(self, tr_type: str = WS_TR_TRADE) -> set[str]:
        """Return a copy of currently registered symbols for a given TR type."""
        return set(self._symbol_subs.get(tr_type, set()))

    def on_trade(self, handler: TradeHandler) -> None:
        self._trade_handlers.append(handler)

    def on_orderbook(self, handler: OrderbookHandler) -> None:
        self._orderbook_handlers.append(handler)

    def on_fill(self, handler: FillHandler) -> None:
        self._fill_handlers.append(handler)

    def on_balance(self, handler: BalanceHandler) -> None:
        self._balance_handlers.append(handler)

    def on_condition(self, handler: ConditionHandler) -> None:
        self._condition_handlers.append(handler)

    def on_raw_market_frame(self, handler: RawMarketFrameHandler) -> None:
        """Register a hook receiving raw (tr_type, item, values) for 0B/0D recording."""
        self._raw_market_handlers.append(handler)

    # --- Market & Account Stream Subscriptions ---

    async def enable_account_streams(
        self,
        tr_types: Iterable[str] = (WS_TR_ORDER_FILL, WS_TR_BALANCE),
    ) -> None:
        """Register account-level real-time streams (00 order fills, 04 balances) with item=['']."""
        if self._read_only:
            raise ReadOnlyClientError(
                f"Blocked account stream registration {tuple(tr_types)} on read-only "
                f"KiwoomWSClient ({self._ws_url})"
            )
        types_list = sorted({t for t in tr_types})
        new_types = [t for t in types_list if t not in self._account_streams]
        self._account_streams.update(types_list)

        if new_types and self._ws is not None and self._logged_in:
            frame = build_ws_register_frame(tr_types=new_types, symbols=[""], grp_no="2")
            await self._send_json(frame)

    async def subscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = (WS_TR_TRADE, WS_TR_ORDERBOOK),
    ) -> None:
        """Add symbols to the subscription registry and send REG frame only after LOGIN."""
        account_types = sorted({t for t in tr_types if t in WS_ACCOUNT_TR_TYPES})
        symbol_types = [t for t in tr_types if t not in WS_ACCOUNT_TR_TYPES]

        if account_types:
            await self.enable_account_streams(account_types)

        normalized = sorted({normalize_symbol(s) for s in symbols if s.strip()})
        if not normalized or not symbol_types:
            return
        for tr in symbol_types:
            self._symbol_subs.setdefault(tr, set()).update(normalized)

        if self._ws is not None and self._logged_in:
            frame = build_ws_register_frame(tr_types=symbol_types, symbols=normalized, grp_no="1")
            await self._send_json(frame)

    async def unsubscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = (WS_TR_TRADE, WS_TR_ORDERBOOK),
    ) -> None:
        """Remove symbols from registry and send REMOVE frame if logged in."""
        normalized = sorted({normalize_symbol(s) for s in symbols if s.strip()})
        if not normalized:
            return
        types_list = [t for t in tr_types if t not in WS_ACCOUNT_TR_TYPES]
        if not types_list:
            return
        for tr in types_list:
            if tr in self._symbol_subs:
                self._symbol_subs[tr].difference_update(normalized)

        if self._ws is not None and self._logged_in:
            frame = build_ws_remove_frame(tr_types=types_list, symbols=normalized, grp_no="1")
            await self._send_json(frame)

    async def sync_watchlist(
        self,
        target_symbols: Iterable[str],
        tr_types: Iterable[str] = (WS_TR_TRADE, WS_TR_ORDERBOOK),
    ) -> tuple[list[str], list[str]]:
        """Diff-update subscriptions: cleanly REMOVE dropped symbols before REG new ones."""
        types_list = [t for t in tr_types if t not in WS_ACCOUNT_TR_TYPES]
        target_set = {normalize_symbol(s) for s in target_symbols if s.strip()}
        current_set: set[str] = set()
        for tr in types_list:
            current_set.update(self._symbol_subs.get(tr, set()))

        removed = sorted(current_set - target_set)
        added = sorted(target_set - current_set)

        if removed:
            await self.unsubscribe_symbols(removed, tr_types=types_list)
        if added:
            await self.subscribe_symbols(added, tr_types=types_list)
        return removed, added

    # --- Real-time Condition Search (CNSRLST / CNSRREQ / CNSRCLR) ---

    async def fetch_condition_list(self, *, timeout: float | None = None) -> dict[str, str]:
        """Query HTS condition list (`CNSRLST`) and update `{condition_name: seq}` mapping."""
        if self._ws is None or not self._logged_in:
            raise KiwoomWebSocketError("WebSocket must be connected and logged in for CNSRLST")

        effective_timeout = timeout or self._condition_timeout
        async with self._cnsrlst_lock:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[dict[str, str]] = loop.create_future()
            self._pending_cnsrlst = fut
            try:
                await self._send_json(build_ws_condition_list_frame())
                mapping = await asyncio.wait_for(fut, timeout=effective_timeout)
            except TimeoutError as exc:
                raise KiwoomWebSocketError("Timed out waiting for CNSRLST response") from exc
            finally:
                self._pending_cnsrlst = None

            self._condition_name_to_seq = dict(mapping)
            self._condition_seq_to_name = {seq: name for name, seq in mapping.items()}
            return dict(mapping)

    async def register_condition_by_name(
        self,
        condition_name: str,
        *,
        stex_tp: str = KIWOOM_CONDITION_EXCHANGE_KRX,
        timeout: float | None = None,
    ) -> list[ConditionEvent]:
        """Resolve condition name via CNSRLST and register real-time stream via CNSRREQ.

        Enforces KRX exchange (`stex_tp="K"`) and Kiwoom's max 10 active conditions limit.
        If called before the WebSocket connects, the condition name is queued and registered
        automatically once connected & logged in.
        """
        cleaned_name = condition_name.strip()
        if not cleaned_name:
            raise KiwoomWebSocketError("Condition name must be non-empty")

        resolved_stex = stex_tp.strip().upper()
        if resolved_stex != KIWOOM_CONDITION_EXCHANGE_KRX:
            raise UnsupportedExchangeError(
                f"Condition search stex_tp={stex_tp!r} is unsupported; KRX ('K') is required"
            )

        if (
            cleaned_name not in self._active_condition_names
            and len(self._active_condition_names) >= self._max_active_conditions
        ):
            raise KiwoomWebSocketError(
                f"Cannot register condition {cleaned_name!r}: max {self._max_active_conditions} "
                "active real-time conditions limit reached"
            )

        if self._ws is None or not self._logged_in:
            self._active_condition_names[cleaned_name] = resolved_stex
            return []

        if cleaned_name not in self._condition_name_to_seq:
            await self.fetch_condition_list(timeout=timeout)

        seq = self._condition_name_to_seq.get(cleaned_name)
        if seq is None:
            raise KiwoomWebSocketError(
                f"Condition {cleaned_name!r} not found in CNSRLST "
                f"(available={sorted(self._condition_name_to_seq.keys())})"
            )

        events = await self._send_cnsrreq(
            condition_name=cleaned_name,
            seq=seq,
            stex_tp=resolved_stex,
            timeout=timeout,
        )
        self._active_condition_names[cleaned_name] = resolved_stex
        for ev in events:
            await self._invoke_handlers(self._condition_handlers, ev)
        return events

    async def unregister_condition_by_name(self, condition_name: str) -> None:
        """Unregister an active real-time condition (`CNSRCLR`) by its name."""
        cleaned_name = condition_name.strip()
        self._active_condition_names.pop(cleaned_name, None)

        seq = self._condition_name_to_seq.get(cleaned_name)
        if seq is not None and self._ws is not None and self._logged_in:
            await self._send_json(build_ws_condition_clear_frame(seq=seq))

    async def _send_cnsrreq(
        self,
        *,
        condition_name: str,
        seq: str,
        stex_tp: str,
        timeout: float | None = None,
    ) -> list[ConditionEvent]:
        effective_timeout = timeout or self._condition_timeout
        async with self._cnsrreq_lock:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[list[ConditionEvent]] = loop.create_future()
            self._pending_cnsrreq = (condition_name, seq, fut)
            try:
                frame = build_ws_condition_req_frame(seq=seq, search_type="1", stex_tp=stex_tp)
                await self._send_json(frame)
                return await asyncio.wait_for(fut, timeout=effective_timeout)
            except TimeoutError as exc:
                raise KiwoomWebSocketError(
                    f"Timed out waiting for CNSRREQ response for {condition_name!r} (seq={seq})"
                ) from exc
            finally:
                self._pending_cnsrreq = None

    # --- Lifecycle & Reconnect Loop ---

    async def start(self) -> None:
        """Start the background WebSocket connection & auto-reconnect loop."""
        if self._runner_task is not None and not self._runner_task.done():
            return
        self._stop_event.clear()
        self._runner_task = asyncio.create_task(self._run_loop())

    async def wait_connected(self, timeout: float = 10.0) -> None:
        """Await until the WebSocket is logged in and all subscriptions/conditions are restored."""
        await asyncio.wait_for(self._connected_event.wait(), timeout=timeout)

    async def stop(self) -> None:
        """Gracefully close the WebSocket connection and stop reconnection."""
        self._stop_event.set()
        self._connected_event.clear()
        self._logged_in = False
        self._fail_pending_requests(KiwoomWebSocketError("WebSocket client stopped"))
        ws = self._ws
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                logger.debug("Ignored error closing WebSocket during stop", exc_info=True)
        if self._runner_task is not None:
            self._runner_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._runner_task
            self._runner_task = None

    def _fail_pending_requests(self, exc: Exception) -> None:
        if self._pending_cnsrlst is not None and not self._pending_cnsrlst.done():
            self._pending_cnsrlst.set_exception(exc)
        if self._pending_cnsrreq is not None:
            _, _, fut = self._pending_cnsrreq
            if not fut.done():
                fut.set_exception(exc)

    async def _send_raw(self, raw_payload: str) -> None:
        """Send an exact raw text payload over the active WebSocket connection."""
        ws = self._ws
        if ws is None:
            return
        async with self._send_lock:
            await ws.send(raw_payload)

    async def _send_json(self, frame: dict[str, Any]) -> None:
        await self._send_raw(json.dumps(frame, ensure_ascii=False))

    def _compute_backoff(self, attempt: int) -> float:
        raw = min(self._reconnect_max, self._reconnect_base * (2**attempt))
        jittered = raw * self._jitter(0.8, 1.2)
        return min(self._reconnect_max, max(0.0, jittered))

    async def _run_loop(self) -> None:
        attempt = 0
        has_connected_once = False

        while not self._stop_event.is_set():
            receive_task: asyncio.Task[None] | None = None
            try:
                token = await self._auth.get_token()
                async with self._connect_fn(
                    self._ws_url,
                    ping_interval=self._ping_interval,
                ) as ws:
                    self._ws = ws
                    self._logged_in = False
                    await self._perform_login(ws, token)
                    self._logged_in = True

                    # Start receiving frames BEFORE restoring subscriptions so CNSRLST/CNSRREQ
                    # replies and PING frames are pumped concurrently without deadlocking.
                    receive_task = asyncio.create_task(self._receive_loop(ws))
                    await self._restore_subscriptions()

                    if has_connected_once:
                        self._reconnect_count += 1
                        logger.info(
                            "Kiwoom WS reconnected and restored subscriptions/conditions (count=%d)",
                            self._reconnect_count,
                        )
                    else:
                        has_connected_once = True
                        logger.info("Kiwoom WS connected and authenticated")

                    attempt = 0
                    self._connected_event.set()
                    await receive_task

                if not self._stop_event.is_set():
                    delay = self._compute_backoff(attempt)
                    attempt += 1
                    logger.warning(
                        "Kiwoom WS closed by server; reconnecting in %.2fs (attempt %d)",
                        delay,
                        attempt,
                    )
                    self._connected_event.clear()
                    self._logged_in = False
                    self._ws = None
                    await self._sleep(delay)

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                delay = self._compute_backoff(attempt)
                attempt += 1
                logger.warning(
                    "Kiwoom WS disconnected (%s); reconnecting in %.2fs (attempt %d)",
                    exc,
                    delay,
                    attempt,
                )
                self._connected_event.clear()
                self._logged_in = False
                self._ws = None
                await self._sleep(delay)
            finally:
                if receive_task is not None and not receive_task.done():
                    receive_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await receive_task
                self._fail_pending_requests(KiwoomWebSocketError("WebSocket disconnected"))
                self._connected_event.clear()
                self._logged_in = False
                self._ws = None

    async def _perform_login(self, ws: Any, token: str) -> None:
        """Send LOGIN and wait strictly for LOGIN response with return_code == 0/'0'."""
        await self._send_json(build_ws_login_frame(token))

        async def _await_login_reply() -> dict[str, Any]:
            while True:
                raw_reply = await ws.recv()
                text = (
                    raw_reply.decode("utf-8") if isinstance(raw_reply, bytes) else str(raw_reply)
                )
                try:
                    reply = json.loads(text)
                except ValueError as exc:
                    raise KiwoomWebSocketError("Invalid JSON in Kiwoom WS LOGIN response") from exc

                trnm = str(reply.get("trnm", "")).upper()
                if trnm == "PING":
                    await self._send_raw(text)
                    continue
                if trnm in ("LOGIN", ""):
                    return reply

        try:
            reply = await asyncio.wait_for(_await_login_reply(), timeout=self._login_timeout)
        except TimeoutError as exc:
            raise KiwoomWebSocketError("Timed out waiting for Kiwoom WS LOGIN response") from exc

        return_code = reply.get("return_code")
        if not is_success_return_code(return_code):
            self._auth.invalidate(expected_token=token)
            raise KiwoomWebSocketError(
                f"Kiwoom WS LOGIN rejected (code={return_code}): {reply.get('return_msg', '')}"
            )

    async def _restore_subscriptions(self) -> None:
        if not self._logged_in:
            return

        if self._account_streams:
            frame = build_ws_register_frame(
                tr_types=sorted(self._account_streams),
                symbols=[""],
                grp_no="2",
            )
            await self._send_json(frame)

        # Group TR types that share identical symbol sets to keep REG frames concise.
        symbol_to_types: dict[tuple[str, ...], list[str]] = {}
        for tr_type, symbols in sorted(self._symbol_subs.items()):
            if not symbols:
                continue
            key = tuple(sorted(symbols))
            symbol_to_types.setdefault(key, []).append(tr_type)

        for sym_tuple, tr_types in symbol_to_types.items():
            frame = build_ws_register_frame(
                tr_types=tr_types,
                symbols=list(sym_tuple),
                grp_no="1",
            )
            await self._send_json(frame)

        # Re-fetch CNSRLST and re-register all active conditions by name so shifted seqs self-heal.
        if self._active_condition_names:
            mapping = await self.fetch_condition_list()
            for cond_name, stex_tp in list(self._active_condition_names.items()):
                seq = mapping.get(cond_name)
                if seq is None:
                    logger.error(
                        "Active condition %r missing from CNSRLST during reconnect recovery",
                        cond_name,
                    )
                    continue
                events = await self._send_cnsrreq(
                    condition_name=cond_name,
                    seq=seq,
                    stex_tp=stex_tp,
                )
                for ev in events:
                    await self._invoke_handlers(self._condition_handlers, ev)

    async def _receive_loop(self, ws: Any) -> None:
        try:
            async for raw_message in ws:
                if self._stop_event.is_set():
                    break
                await self._handle_raw_message(raw_message)
        finally:
            self._fail_pending_requests(KiwoomWebSocketError("WebSocket receive loop ended"))

    async def _handle_raw_message(self, raw_message: str | bytes) -> None:
        try:
            text = raw_message.decode("utf-8") if isinstance(raw_message, bytes) else raw_message
            message = json.loads(text)
        except (UnicodeDecodeError, ValueError):
            logger.warning("Ignoring malformed Kiwoom WS frame")
            return

        trnm = str(message.get("trnm", "")).upper()
        if trnm == "PING":
            # Echo exact original PING frame verbatim without re-serialization
            await self._send_raw(text)
            return

        if trnm == "CNSRLST":
            self._handle_cnsrlst_reply(message)
            return

        if trnm == "CNSRREQ":
            self._handle_cnsrreq_reply(message)
            return

        if trnm == "CNSRCLR":
            return

        if trnm != "REAL":
            return

        entries = message.get("data")
        if not isinstance(entries, list):
            return

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            tr_type = str(entry.get("type", "")).strip()
            item = str(entry.get("item", "")).strip()
            values = entry.get("values")
            if not isinstance(values, dict):
                continue
            await self._dispatch_real_entry(tr_type, item, values)

    def _handle_cnsrlst_reply(self, message: dict[str, Any]) -> None:
        fut = self._pending_cnsrlst
        if fut is None or fut.done():
            return
        return_code = message.get("return_code")
        if return_code is not None and not is_success_return_code(return_code):
            fut.set_exception(
                KiwoomWebSocketError(
                    f"CNSRLST failed (code={return_code}): {message.get('return_msg', '')}"
                )
            )
            return
        fut.set_result(parse_ws_condition_list(message))

    def _handle_cnsrreq_reply(self, message: dict[str, Any]) -> None:
        pending = self._pending_cnsrreq
        if pending is None:
            return
        cond_name, seq, fut = pending
        if fut.done():
            return
        return_code = message.get("return_code")
        if return_code is not None and not is_success_return_code(return_code):
            fut.set_exception(
                KiwoomWebSocketError(
                    f"CNSRREQ failed for {cond_name!r} (code={return_code}): "
                    f"{message.get('return_msg', '')}"
                )
            )
            return
        events = parse_ws_condition_initial_matches(message, condition_name=cond_name, seq=seq)
        fut.set_result(events)

    async def _dispatch_real_entry(
        self,
        tr_type: str,
        item: str,
        values: dict[str, Any],
    ) -> None:
        if tr_type in (WS_TR_TRADE, WS_TR_ORDERBOOK) and self._raw_market_handlers:
            for raw_handler in self._raw_market_handlers:
                try:
                    await raw_handler(tr_type, item, values)
                except Exception:
                    logger.exception("Unhandled error in raw market frame handler")

        if tr_type == WS_TR_TRADE:
            tick = parse_ws_trade_tick(item, values)
            if tick is not None:
                await self._invoke_handlers(self._trade_handlers, tick)
        elif tr_type == WS_TR_ORDERBOOK:
            ob = parse_ws_orderbook(item, values)
            if ob is not None:
                await self._invoke_handlers(self._orderbook_handlers, ob)
        elif tr_type == WS_TR_ORDER_FILL:
            fill = parse_ws_fill(item, values)
            if fill is not None:
                await self._invoke_handlers(self._fill_handlers, fill)
        elif tr_type == WS_TR_BALANCE:
            bal = parse_ws_balance(item, values)
            if bal is not None:
                await self._invoke_handlers(self._balance_handlers, bal)
        elif tr_type == WS_TR_CONDITION:
            cond_event = parse_ws_condition_realtime(
                item,
                values,
                seq_to_name=self._condition_seq_to_name,
            )
            if cond_event is not None:
                await self._invoke_handlers(self._condition_handlers, cond_event)

    @staticmethod
    async def _invoke_handlers(handlers: list[Callable[[Any], Awaitable[None]]], event: Any) -> None:
        for handler in handlers:
            try:
                await handler(event)
            except Exception:
                logger.exception("Unhandled error in Kiwoom WS event handler")
