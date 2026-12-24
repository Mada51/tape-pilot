"""Async per-symbol program (arbitrage / non-arbitrage) trading flow cache.

Polls watchlist symbols at a low-frequency interval (default 25s) using Kiwoom
`ka90008` (종목시간별프로그램매매추이) with automatic fallback to `ka90004`
(종목별프로그램매매현황) and optional non-arbitrage breakdown via `ka10010`.
On API errors, mock-server unsupported responses, or stale data, fails open to
`UNKNOWN` (NEUTRAL) and logs a single WARNING.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from tape_pilot.config import MarketDataSource, ProgramSupplyConfig
from tape_pilot.kiwoom.exceptions import KiwoomRateLimitError
from tape_pilot.kiwoom.schemas import normalize_kiwoom_numeric_str, parse_signed_million_krw
from tape_pilot.models.market import ProgramSupplySnapshot, SupplyStatus
from tape_pilot.models.symbol import normalize_symbol

logger = logging.getLogger(__name__)

KST = timezone(timedelta(hours=9))
_FIVE_MIN_SECONDS = 300.0
_MAX_HISTORY_SECONDS = 900.0


def _is_rate_limit_error(exc: Exception) -> bool:
    return isinstance(exc, KiwoomRateLimitError) or "429" in str(exc)


def _parse_hhmmss_seconds(raw: Any) -> int | None:
    text = str(raw or "").strip()
    if len(text) < 6 or not text[:6].isdigit():
        return None
    hh = int(text[0:2])
    mm = int(text[2:4])
    ss = int(text[4:6])
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    return hh * 3600 + mm * 60 + ss


class ProgramSupplyCache:
    """In-memory per-symbol cache of program & non-arbitrage net buy telemetry."""

    def __init__(
        self,
        config: ProgramSupplyConfig | None = None,
        rest_client: Any | None = None,
        *,
        market_data_source: MarketDataSource = MarketDataSource.PAPER,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config or ProgramSupplyConfig()
        self._rest_client = rest_client
        self._market_data_source = market_data_source
        self._sleep = sleep
        self._poll_lock = asyncio.Lock()
        self._snapshots: dict[str, ProgramSupplySnapshot] = {}
        self._history: dict[str, deque[tuple[datetime, int]]] = {}
        self._last_poll_at: datetime | None = None
        self._warned_unavailable: bool = False
        self._ka90008_unavailable: bool = False
        self._ka10010_unavailable: bool = False

    @property
    def config(self) -> ProgramSupplyConfig:
        return self._config

    @property
    def market_data_source(self) -> MarketDataSource:
        return self._market_data_source

    @property
    def effective_fetch_ka10010(self) -> bool:
        """True when ka10010 (arb/non-arb detail) should be fetched for the active data source."""
        return self._config.is_ka10010_enabled(self._market_data_source)

    def should_poll(self, now: datetime | None = None) -> bool:
        """Return True when the polling interval has elapsed."""
        if not self._config.enabled or self._rest_client is None:
            return False
        ts = now or datetime.now(UTC)
        if self._last_poll_at is None:
            return True
        return (ts - self._last_poll_at).total_seconds() >= self._config.poll_interval_seconds

    def get(self, symbol: str, now: datetime | None = None) -> ProgramSupplySnapshot:
        """Return the cached supply snapshot in 0ms, failing open to UNKNOWN if stale/missing."""
        sym = normalize_symbol(symbol)
        if not self._config.enabled:
            return ProgramSupplySnapshot(
                symbol=sym,
                status=SupplyStatus.UNKNOWN,
                source="disabled",
            )

        snap = self._snapshots.get(sym)
        if snap is None:
            return ProgramSupplySnapshot(
                symbol=sym,
                status=SupplyStatus.UNKNOWN,
                source="uninitialized",
            )

        ts = now or datetime.now(UTC)
        if (
            snap.updated_at is not None
            and (ts - snap.updated_at).total_seconds() > self._config.stale_seconds
        ):
            return snap.model_copy(
                update={
                    "status": SupplyStatus.UNKNOWN,
                    "is_stale": True,
                }
            )
        return snap

    def ingest_snapshot(self, snapshot: ProgramSupplySnapshot) -> ProgramSupplySnapshot:
        """Directly inject a ProgramSupplySnapshot (used by ReplayFeed and tests)."""
        sym = normalize_symbol(snapshot.symbol)
        ts = snapshot.updated_at or datetime.now(UTC)
        if snapshot.program_net_buy_krw is not None:
            self._append_history(sym, ts, snapshot.program_net_buy_krw)
        self._snapshots[sym] = snapshot
        return snapshot

    def remove_symbol(self, symbol: str) -> None:
        sym = normalize_symbol(symbol)
        self._snapshots.pop(sym, None)
        self._history.pop(sym, None)

    def prune_symbols(self, active_symbols: Iterable[str]) -> None:
        active = {normalize_symbol(s) for s in active_symbols}
        for sym in list(self._snapshots):
            if sym not in active:
                self.remove_symbol(sym)

    def record_observation(
        self,
        *,
        symbol: str,
        program_net_buy_krw: int,
        source: str,
        non_arb_net_buy_krw: int | None = None,
        arb_net_buy_krw: int | None = None,
        program_delta_5m_krw: int | None = None,
        now: datetime | None = None,
    ) -> ProgramSupplySnapshot:
        """Record a polled per-symbol program flow observation and compute 5m delta."""
        sym = normalize_symbol(symbol)
        ts = now or datetime.now(UTC)
        self._append_history(sym, ts, program_net_buy_krw)

        delta_5m = program_delta_5m_krw
        if delta_5m is None:
            delta_5m = self._compute_5m_delta_krw(sym, now=ts, current_net_krw=program_net_buy_krw)

        snapshot = ProgramSupplySnapshot(
            symbol=sym,
            status=SupplyStatus.AVAILABLE,
            source=source,
            program_net_buy_krw=program_net_buy_krw,
            non_arb_net_buy_krw=non_arb_net_buy_krw,
            arb_net_buy_krw=arb_net_buy_krw,
            program_delta_5m_krw=delta_5m,
            updated_at=ts,
            is_stale=False,
        )
        self._snapshots[sym] = snapshot
        self._warned_unavailable = False
        return snapshot

    async def poll_symbols(
        self,
        symbols: Iterable[str],
        *,
        now: datetime | None = None,
    ) -> dict[str, ProgramSupplySnapshot]:
        """Poll program flow sequentially with configurable per-symbol pacing to avoid HTTP 429 bursts."""
        ts = now or datetime.now(UTC)
        normalized = list(dict.fromkeys(normalize_symbol(s) for s in symbols if normalize_symbol(s)))
        if not normalized or not self._config.enabled or self._rest_client is None:
            return {}

        async with self._poll_lock:
            self._last_poll_at = ts
            date_str = ts.astimezone(KST).strftime("%Y%m%d")
            results: dict[str, ProgramSupplySnapshot] = {}
            pacing = self._config.symbol_poll_pacing_seconds
            made_request = False
            rate_limited_hit = False

            # Primary: sequential per-symbol ka90008 (종목시간별프로그램매매추이) with pacing
            missing_for_fallback: list[str] = []
            if not self._ka90008_unavailable:
                ka90008_errors = 0
                for sym in normalized:
                    if made_request and pacing > 0.0:
                        await self._sleep(pacing)
                    made_request = True
                    snap, rate_limited = await self._poll_symbol_ka90008(
                        sym,
                        date_str=date_str,
                        now=ts,
                    )
                    if snap is not None:
                        results[sym] = snap
                    elif rate_limited:
                        rate_limited_hit = True
                        logger.warning(
                            "ProgramSupplyCache hit HTTP 429 on ka90008(%s); stopping remaining symbols for this cycle",
                            sym,
                        )
                        break
                    else:
                        missing_for_fallback.append(sym)
                        ka90008_errors += 1
                if not rate_limited_hit and ka90008_errors == len(normalized):
                    self._ka90008_unavailable = True
            else:
                missing_for_fallback = list(normalized)

            # Fallback: market-wide ka90004 (종목별프로그램매매현황) for non-429 unresolved symbols
            if missing_for_fallback and not rate_limited_hit:
                fallback_map = await self._poll_market_ka90004(
                    set(missing_for_fallback),
                    date_str=date_str,
                    now=ts,
                    made_prior_request=made_request,
                )
                for sym in missing_for_fallback:
                    if sym in fallback_map:
                        results[sym] = fallback_map[sym]
                    else:
                        unknown = ProgramSupplySnapshot(
                            symbol=sym,
                            status=SupplyStatus.UNKNOWN,
                            source="fallback",
                            updated_at=ts,
                            is_stale=True,
                        )
                        self._snapshots.setdefault(sym, unknown)
                        results[sym] = unknown

                if not fallback_map and not results:
                    self._log_unavailable_once(
                        "both ka90008 and ka90004 returned no program flow data"
                    )

            return results

    async def _poll_symbol_ka90008(
        self,
        symbol: str,
        *,
        date_str: str,
        now: datetime,
    ) -> tuple[ProgramSupplySnapshot | None, bool]:
        try:
            data = await self._rest_client.get_symbol_program_trend(
                symbol=symbol,
                date=date_str,
                amt_qty_tp="1",
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                return None, True
            self._log_unavailable_once(f"ka90008({symbol}) error: {exc}")
            return None, False

        rows = data.get("stk_tm_prm_trde_trnsn") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows:
            return None, False

        # Each row carries cumulative program net buy in million KRW (백만원 -> x 1,000,000 KRW).
        # Kiwoom returns up to ~200 rows descending by `tm` (HHmmss), sometimes with double signs ('--16').
        parsed_rows: list[tuple[int | None, int, dict[str, Any]]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_net = row.get("prm_netprps_amt")
            if not normalize_kiwoom_numeric_str(raw_net):
                continue
            net_krw = parse_signed_million_krw(raw_net)
            tm_sec = _parse_hhmmss_seconds(row.get("tm"))
            parsed_rows.append((tm_sec, net_krw, row))

        if not parsed_rows:
            return None, False

        # Identify the newest row (highest `tm`, breaking ties by earliest index since Kiwoom is desc)
        latest_idx = 0
        latest_sec = parsed_rows[0][0]
        if latest_sec is not None:
            for idx, (row_sec, _, _) in enumerate(parsed_rows[1:], start=1):
                if row_sec is not None and row_sec > latest_sec:
                    latest_sec = row_sec
                    latest_idx = idx
        latest_sec, latest_net_krw, latest_row = parsed_rows[latest_idx]

        delta_5m: int | None = None
        if latest_sec is not None and len(parsed_rows) >= 2:
            target_sec = latest_sec - int(_FIVE_MIN_SECONDS)
            # 1. Pick the row closest to `>= 300s` earlier (max row_sec <= target_sec) for instant 5m delta on poll #1
            best_anchor_sec: int | None = None
            best_anchor_net: int | None = None
            oldest_sec: int | None = None
            oldest_net: int | None = None

            for idx, (row_sec, row_net, _) in enumerate(parsed_rows):
                if idx == latest_idx or row_sec is None:
                    continue
                if row_sec <= target_sec and (
                    best_anchor_sec is None or row_sec > best_anchor_sec
                ):
                    best_anchor_sec = row_sec
                    best_anchor_net = row_net
                if row_sec < latest_sec and (oldest_sec is None or row_sec < oldest_sec):
                    oldest_sec = row_sec
                    oldest_net = row_net

            if best_anchor_net is not None:
                delta_5m = latest_net_krw - best_anchor_net
            else:
                # 2. If 200 intraday ticks span < 300s, check rolling in-memory history for a full >= 5m anchor
                hist_5m = self._compute_5m_delta_krw(
                    symbol,
                    now=now,
                    current_net_krw=latest_net_krw,
                    require_full_window=True,
                )
                if hist_5m is not None:
                    delta_5m = hist_5m
                elif oldest_net is not None:
                    # 3. Early-session fallback: delta from oldest available intraday point
                    delta_5m = latest_net_krw - oldest_net

        # Optional non-arb / arb breakdown: inline if present, or opt-in ka10010 (disabled by default
        # because Kiwoom mock server returns empty strings for ka10010 dfrt_trst_*/ndiffpro_trst_*).
        non_arb_krw: int | None = None
        arb_krw: int | None = None
        if normalize_kiwoom_numeric_str(latest_row.get("ndiffpro_trst_netprps_amt")):
            non_arb_krw = parse_signed_million_krw(latest_row.get("ndiffpro_trst_netprps_amt"))
        if normalize_kiwoom_numeric_str(latest_row.get("dfrt_trst_netprps_amt")):
            arb_krw = parse_signed_million_krw(latest_row.get("dfrt_trst_netprps_amt"))

        if (
            self.effective_fetch_ka10010
            and (non_arb_krw is None or arb_krw is None)
            and not self._ka10010_unavailable
            and hasattr(self._rest_client, "get_sector_program_flow")
        ):
            fetched_arb, fetched_non_arb = await self._try_fetch_ka10010(symbol)
            if arb_krw is None:
                arb_krw = fetched_arb
            if non_arb_krw is None:
                non_arb_krw = fetched_non_arb

        return (
            self.record_observation(
                symbol=symbol,
                program_net_buy_krw=latest_net_krw,
                non_arb_net_buy_krw=non_arb_krw,
                arb_net_buy_krw=arb_krw,
                program_delta_5m_krw=delta_5m,
                source="ka90008",
                now=now,
            ),
            False,
        )

    async def _try_fetch_ka10010(self, symbol: str) -> tuple[int | None, int | None]:
        try:
            data = await self._rest_client.get_sector_program_flow(symbol=symbol)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                logger.warning(
                    "ProgramSupplyCache hit HTTP 429 on ka10010(%s); skipping detail for this cycle",
                    symbol,
                )
                return None, None
            self._ka10010_unavailable = True
            return None, None
        if not isinstance(data, dict):
            self._ka10010_unavailable = True
            return None, None

        raw_arb = normalize_kiwoom_numeric_str(data.get("dfrt_trst_netprps_amt"))
        raw_non_arb = normalize_kiwoom_numeric_str(data.get("ndiffpro_trst_netprps_amt"))
        if not raw_arb and not raw_non_arb:
            self._ka10010_unavailable = True
            return None, None

        arb = parse_signed_million_krw(raw_arb) if raw_arb else None
        non_arb = parse_signed_million_krw(raw_non_arb) if raw_non_arb else None
        return arb, non_arb

    async def _poll_market_ka90004(
        self,
        target_symbols: set[str],
        *,
        date_str: str,
        now: datetime,
        made_prior_request: bool = False,
    ) -> dict[str, ProgramSupplySnapshot]:
        matched: dict[str, ProgramSupplySnapshot] = {}
        pacing = self._config.symbol_poll_pacing_seconds
        made_request = made_prior_request
        for market_tp in ("P00101", "P10102"):
            if len(matched) == len(target_symbols):
                break
            if made_request and pacing > 0.0:
                await self._sleep(pacing)
            made_request = True
            try:
                data = await self._rest_client.get_program_trading_status(
                    date=date_str,
                    mrkt_tp=market_tp,
                    stex_tp="1",
                )
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    logger.warning(
                        "ProgramSupplyCache hit HTTP 429 on ka90004(%s); stopping fallback for this cycle",
                        market_tp,
                    )
                    break
                self._log_unavailable_once(f"ka90004({market_tp}) error: {exc}")
                continue

            rows = data.get("stk_prm_trde_prst") if isinstance(data, dict) else None
            if not isinstance(rows, list):
                continue

            for row in rows:
                if not isinstance(row, dict):
                    continue
                sym = normalize_symbol(str(row.get("stk_cd", "")))
                if sym not in target_symbols or sym in matched:
                    continue
                raw_net = row.get("netprps_prica")
                if not normalize_kiwoom_numeric_str(raw_net):
                    continue
                # Verified against live paper probe: ka90004 `netprps_prica` is in million KRW (백만원)
                net_krw = parse_signed_million_krw(raw_net)
                matched[sym] = self.record_observation(
                    symbol=sym,
                    program_net_buy_krw=net_krw,
                    source=f"ka90004:{market_tp}",
                    now=now,
                )
        return matched

    def _log_unavailable_once(self, detail: str) -> None:
        if not self._warned_unavailable:
            logger.warning(
                "ProgramSupplyCache failing open to UNKNOWN (suppressed on repeats): %s",
                detail,
            )
            self._warned_unavailable = True

    def _append_history(self, symbol: str, ts: datetime, net_krw: int) -> None:
        hist = self._history.setdefault(symbol, deque())
        if hist and ts < hist[-1][0]:
            return
        hist.append((ts, net_krw))
        cutoff = ts - timedelta(seconds=_MAX_HISTORY_SECONDS)
        while hist and hist[0][0] < cutoff:
            hist.popleft()

    def _compute_5m_delta_krw(
        self,
        symbol: str,
        *,
        now: datetime,
        current_net_krw: int,
        require_full_window: bool = False,
    ) -> int | None:
        hist = self._history.get(symbol)
        if not hist or len(hist) < 2:
            return None

        target = now - timedelta(seconds=_FIVE_MIN_SECONDS)
        anchor_val: int | None = None
        for sample_ts, sample_val in hist:
            if sample_ts <= target:
                anchor_val = sample_val
            else:
                break

        if anchor_val is None and not require_full_window:
            oldest_ts, oldest_val = hist[0]
            if (now - oldest_ts).total_seconds() >= 1.0:
                anchor_val = oldest_val

        if anchor_val is None:
            return None
        return current_net_krw - anchor_val
