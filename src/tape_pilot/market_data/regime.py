"""Async market regime tracker (KOSPI200 index ka20001 with KODEX200 ka10001 fallback).

Polls at a low-frequency interval (default 12s) using LOW rate-limiter priority so the
0ms real-time trade/orderbook path is never blocked. On API errors, mock-server
unsupported responses, or stale data, fails open to `NEUTRAL` and logs a single WARNING.
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any

from tape_pilot.config import MarketRegimeConfig
from tape_pilot.kiwoom.schemas import parse_padded_float
from tape_pilot.models.market import MarketRegimeSnapshot, MarketRegimeState

logger = logging.getLogger(__name__)

_FIVE_MIN_SECONDS = 300.0
_MAX_HISTORY_SECONDS = 900.0


def _parse_hhmmss_seconds(raw: Any) -> int | None:
    """Parse Kiwoom `HHmmss` (e.g. '093500') string into seconds since midnight."""
    text = str(raw or "").strip()
    if len(text) < 6 or not text[:6].isdigit():
        return None
    hh = int(text[0:2])
    mm = int(text[2:4])
    ss = int(text[4:6])
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    return hh * 3600 + mm * 60 + ss


class MarketRegimeTracker:
    """Maintains cached broad-market regime state (`RISK_ON` / `NEUTRAL` / `RISK_OFF`)."""

    def __init__(
        self,
        config: MarketRegimeConfig | None = None,
        rest_client: Any | None = None,
    ) -> None:
        self._config = config or MarketRegimeConfig()
        self._rest_client = rest_client
        self._history: deque[tuple[datetime, float]] = deque()
        self._latest: MarketRegimeSnapshot | None = None
        self._last_poll_at: datetime | None = None
        self._warned_unavailable: bool = False
        self._ka20001_failed_logged: bool = False

    @property
    def config(self) -> MarketRegimeConfig:
        return self._config

    def should_poll(self, now: datetime | None = None) -> bool:
        """Return True when the async poll interval has elapsed."""
        if not self._config.enabled or self._rest_client is None:
            return False
        ts = now or datetime.now(UTC)
        if self._last_poll_at is None:
            return True
        return (ts - self._last_poll_at).total_seconds() >= self._config.poll_interval_seconds

    def get_current(self, now: datetime | None = None) -> MarketRegimeSnapshot:
        """Return the latest regime snapshot in 0ms, failing open to NEUTRAL if stale/missing."""
        if not self._config.enabled:
            return MarketRegimeSnapshot(
                regime=MarketRegimeState.NEUTRAL,
                source="disabled",
                reason="disabled",
            )
        if self._latest is None:
            return MarketRegimeSnapshot(
                regime=MarketRegimeState.NEUTRAL,
                source="unavailable",
                reason="uninitialized",
            )

        ts = now or datetime.now(UTC)
        if (
            self._latest.updated_at is not None
            and (ts - self._latest.updated_at).total_seconds() > self._config.stale_seconds
        ):
            return self._latest.model_copy(
                update={
                    "regime": MarketRegimeState.NEUTRAL,
                    "is_stale": True,
                    "reason": "stale_fail_open",
                }
            )
        return self._latest

    def ingest_snapshot(self, snapshot: MarketRegimeSnapshot) -> MarketRegimeSnapshot:
        """Directly inject a regime snapshot (used by offline ReplayFeed and tests)."""
        ts = snapshot.updated_at or datetime.now(UTC)
        if snapshot.index_value > 0:
            self._append_history(ts, snapshot.index_value)
        self._latest = snapshot
        self._last_poll_at = ts
        return snapshot

    def classify_regime(
        self,
        *,
        change_5m_pct: float | None,
        day_change_pct: float | None,
    ) -> tuple[MarketRegimeState, str]:
        """Classify broad-market regime from 5-minute and intraday percentage changes."""
        cfg = self._config
        if change_5m_pct is not None and change_5m_pct <= cfg.risk_off_5m_drop_pct:
            return (
                MarketRegimeState.RISK_OFF,
                f"5m_drop({change_5m_pct:+.2f}%<={cfg.risk_off_5m_drop_pct:+.2f}%)",
            )
        if day_change_pct is not None and day_change_pct <= cfg.risk_off_day_drop_pct:
            return (
                MarketRegimeState.RISK_OFF,
                f"day_drop({day_change_pct:+.2f}%<={cfg.risk_off_day_drop_pct:+.2f}%)",
            )
        if change_5m_pct is not None and change_5m_pct >= cfg.risk_on_5m_rise_pct:
            return (
                MarketRegimeState.RISK_ON,
                f"5m_rise({change_5m_pct:+.2f}%>={cfg.risk_on_5m_rise_pct:+.2f}%)",
            )
        if (
            day_change_pct is not None
            and day_change_pct >= cfg.risk_on_day_rise_pct
            and (change_5m_pct is None or change_5m_pct >= 0.0)
        ):
            return (
                MarketRegimeState.RISK_ON,
                f"day_rise({day_change_pct:+.2f}%>={cfg.risk_on_day_rise_pct:+.2f}%)",
            )
        return MarketRegimeState.NEUTRAL, "balanced"

    def record_observation(
        self,
        *,
        index_value: float,
        day_change_pct: float | None,
        source: str,
        now: datetime | None = None,
        bootstrap_series: list[dict[str, Any]] | None = None,
    ) -> MarketRegimeSnapshot:
        """Record a polled index/proxy quote and recompute 5m change & regime state."""
        ts = now or datetime.now(UTC)
        if not self._history and bootstrap_series:
            self._bootstrap_history_from_ka20001(bootstrap_series, now=ts)

        self._append_history(ts, index_value)
        change_5m = self._compute_5m_change_pct(now=ts, current_value=index_value)
        regime, reason = self.classify_regime(
            change_5m_pct=change_5m,
            day_change_pct=day_change_pct,
        )
        snapshot = MarketRegimeSnapshot(
            regime=regime,
            source=source,
            index_value=round(index_value, 4),
            regime_5m_change_pct=round(change_5m, 4) if change_5m is not None else None,
            regime_day_change_pct=round(day_change_pct, 4) if day_change_pct is not None else None,
            updated_at=ts,
            is_stale=False,
            reason=reason,
        )
        self._latest = snapshot
        self._last_poll_at = ts
        self._warned_unavailable = False
        return snapshot

    async def poll_once(self, now: datetime | None = None) -> MarketRegimeSnapshot:
        """Poll Kiwoom ka20001 (KOSPI200), falling back to ka10001 (KODEX200) or NEUTRAL."""
        ts = now or datetime.now(UTC)
        if not self._config.enabled:
            return self.get_current(ts)
        if self._rest_client is None:
            return self.get_current(ts)

        self._last_poll_at = ts

        # Primary: ka20001 sector/market index (default KOSPI200 mrkt_tp=2, inds_cd=201)
        try:
            data = await self._rest_client.get_sector_index(
                mrkt_tp=self._config.index_market_type,
                inds_cd=self._config.index_code,
            )
            parsed = self._parse_index_response(data)
            if parsed is not None:
                index_val, day_chg, series = parsed
                return self.record_observation(
                    index_value=index_val,
                    day_change_pct=day_chg,
                    source=f"ka20001:{self._config.index_code}",
                    now=ts,
                    bootstrap_series=series,
                )
        except Exception as exc:
            if not self._ka20001_failed_logged:
                logger.warning(
                    "MarketRegime ka20001(%s/%s) unavailable; falling back to proxy %s: %s",
                    self._config.index_market_type,
                    self._config.index_code,
                    self._config.proxy_symbol,
                    exc,
                )
                self._ka20001_failed_logged = True

        # Fallback: ka10001 stock basic info on KODEX200 proxy (069500)
        try:
            proxy_data = await self._rest_client.get_stock_basic_info(
                symbol=self._config.proxy_symbol,
            )
            parsed_proxy = self._parse_proxy_response(proxy_data)
            if parsed_proxy is not None:
                proxy_price, day_chg = parsed_proxy
                return self.record_observation(
                    index_value=proxy_price,
                    day_change_pct=day_chg,
                    source=f"ka10001:{self._config.proxy_symbol}",
                    now=ts,
                )
        except Exception as exc:
            self._log_unavailable_once(f"proxy ka10001({self._config.proxy_symbol}) error: {exc}")
            return self._fail_open_neutral(ts, reason="api_unavailable_fail_open")

        self._log_unavailable_once("ka20001 and proxy ka10001 returned empty or zero prices")
        return self._fail_open_neutral(ts, reason="empty_response_fail_open")

    def _fail_open_neutral(self, ts: datetime, *, reason: str) -> MarketRegimeSnapshot:
        """Fail open to NEUTRAL without crashing or falsely blocking new trades."""
        fallback = MarketRegimeSnapshot(
            regime=MarketRegimeState.NEUTRAL,
            source="fallback",
            index_value=self._latest.index_value if self._latest is not None else 0.0,
            regime_5m_change_pct=None,
            regime_day_change_pct=None,
            updated_at=ts,
            is_stale=True,
            reason=reason,
        )
        self._latest = fallback
        return fallback

    def _log_unavailable_once(self, detail: str) -> None:
        if not self._warned_unavailable:
            logger.warning(
                "MarketRegimeTracker failing open to NEUTRAL (suppressed on repeats): %s",
                detail,
            )
            self._warned_unavailable = True

    def _parse_index_response(
        self,
        data: dict[str, Any],
    ) -> tuple[float, float | None, list[dict[str, Any]]] | None:
        if not isinstance(data, dict):
            return None
        cur_prc = parse_padded_float(data.get("cur_prc"), absolute=True)
        if cur_prc is None or cur_prc <= 0:
            return None
        day_chg = parse_padded_float(data.get("flu_rt"), default=None, absolute=False)
        raw_series = data.get("inds_cur_prc_tm")
        series = [row for row in raw_series if isinstance(row, dict)] if isinstance(raw_series, list) else []
        return cur_prc, day_chg, series

    def _parse_proxy_response(
        self,
        data: dict[str, Any],
    ) -> tuple[float, float | None] | None:
        if not isinstance(data, dict):
            return None
        cur_prc = parse_padded_float(data.get("cur_prc"), absolute=True)
        if cur_prc is None or cur_prc <= 0:
            return None
        day_chg = parse_padded_float(data.get("flu_rt"), default=None, absolute=False)
        return cur_prc, day_chg

    def _bootstrap_history_from_ka20001(
        self,
        series: list[dict[str, Any]],
        *,
        now: datetime,
    ) -> None:
        """Seed rolling 5m history from ka20001 `inds_cur_prc_tm` rows on initial poll."""
        parsed_points: list[tuple[int, float]] = []
        for row in series:
            sec = _parse_hhmmss_seconds(row.get("tm_n") or row.get("tm"))
            val = parse_padded_float(row.get("cur_prc_n") or row.get("cur_prc"), absolute=True)
            if sec is not None and val is not None and val > 0:
                parsed_points.append((sec, val))
        if not parsed_points:
            return

        latest_sec = max(sec for sec, _ in parsed_points)
        parsed_points.sort(key=lambda item: item[0])
        for sec, val in parsed_points:
            delta_sec = latest_sec - sec
            if 0 < delta_sec <= int(_MAX_HISTORY_SECONDS):
                sample_ts = now - timedelta(seconds=delta_sec)
                self._append_history(sample_ts, val)

    def _append_history(self, ts: datetime, value: float) -> None:
        if self._history and ts < self._history[-1][0]:
            return
        self._history.append((ts, value))
        cutoff = ts - timedelta(seconds=_MAX_HISTORY_SECONDS)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def _compute_5m_change_pct(self, *, now: datetime, current_value: float) -> float | None:
        if len(self._history) < 2 or current_value <= 0:
            return None

        target = now - timedelta(seconds=_FIVE_MIN_SECONDS)
        anchor_val: float | None = None
        for sample_ts, sample_val in self._history:
            if sample_ts <= target:
                anchor_val = sample_val
            else:
                break

        if anchor_val is None:
            oldest_ts, oldest_val = self._history[0]
            if (now - oldest_ts).total_seconds() >= 1.0:
                anchor_val = oldest_val

        if anchor_val is None or anchor_val <= 0:
            return None
        return ((current_value - anchor_val) / anchor_val) * 100.0
