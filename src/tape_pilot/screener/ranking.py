"""REST ranking-based intraday scalping stock screener (ka10032)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, time
from typing import Any, Protocol

from tape_pilot.config import ScreenerConfig
from tape_pilot.kiwoom.schemas import (
    TR_RANKING_TRADING_VALUE,
    parse_million_krw,
    parse_padded_float,
    parse_padded_int,
)
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.screener.base import ScreenerProvider, WatchlistCandidate

logger = logging.getLogger(__name__)


class RankingRESTClient(Protocol):
    """Minimal REST protocol satisfied by KiwoomRESTClient."""

    async def get_trading_value_ranking(
        self,
        *,
        mrkt_tp: str = "000",
        mang_stk_incls: str = "0",
        stex_tp: str = "1",
    ) -> dict[str, Any]: ...


def _extract_ranking_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("trde_prica_upper", "output", "data", "items"):
        val = payload.get(key)
        if isinstance(val, list):
            return [row for row in val if isinstance(row, dict)]
    for val in payload.values():
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val
    return []


class RankingRestScreener(ScreenerProvider):
    """Filters Kiwoom top trading value stocks (ka10032) by configured scalping criteria."""

    def __init__(
        self,
        config: ScreenerConfig,
        *,
        rest_client: RankingRESTClient,
    ) -> None:
        self._config = config
        self._rest_client = rest_client
        self._last_error: str | None = None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def refresh(self, now_kst: time | None = None) -> list[WatchlistCandidate]:
        """Fetch top trading value ranking and filter by change %, value, and strength."""
        del now_kst
        self._last_error = None
        try:
            payload = await self._rest_client.get_trading_value_ranking()
        except Exception as exc:
            self._last_error = f"Ranking TR {TR_RANKING_TRADING_VALUE} failed: {exc}"
            logger.warning("%s", self._last_error)
            return []

        rows = _extract_ranking_rows(payload)
        if not rows:
            self._last_error = f"Ranking TR {TR_RANKING_TRADING_VALUE} returned empty rows"
            logger.warning("%s", self._last_error)
            return []

        now_ts = datetime.now(UTC)
        candidates: list[WatchlistCandidate] = []
        seen: set[str] = set()

        for row in rows:
            raw_code = str(row.get("stk_cd") or row.get("code") or row.get("jmcode") or "")
            symbol = normalize_symbol(raw_code)
            if not symbol or len(symbol) < 6 or symbol in seen:
                continue

            change_pct = parse_padded_float(
                row.get("flu_rt", row.get("change_pct", row.get("prdy_ctrt"))),
                default=None,
            )
            if change_pct is not None and not (
                self._config.min_change_pct <= change_pct <= self._config.max_change_pct
            ):
                continue

            # Kiwoom ka10032 `trde_prica` is denominated in million KRW (백만원); convert to KRW.
            raw_trde_prica = row.get("trde_prica")
            if raw_trde_prica not in (None, ""):
                trading_val = parse_million_krw(raw_trde_prica)
            else:
                trading_val = parse_padded_int(row.get("acml_tr_pbmn", 0), absolute=True)
            if trading_val > 0 and trading_val < self._config.min_trading_value_krw:
                continue

            exec_strength = parse_padded_float(
                row.get("cntr_str", row.get("exec_strength")),
                default=None,
            )
            if exec_strength is not None and exec_strength < self._config.min_exec_strength:
                continue

            seen.add(symbol)
            score = (
                (trading_val / 1_000_000_000.0)
                + (change_pct or 0.0) * 2.0
                + ((exec_strength or 100.0) - 100.0) * 0.2
            )
            candidates.append(
                WatchlistCandidate(
                    symbol=symbol,
                    detection_source=f"ranking:{TR_RANKING_TRADING_VALUE}",
                    priority=50,
                    score=score,
                    first_detected_at=now_ts,
                    last_detected_at=now_ts,
                    reentry_count=0,
                )
            )

        candidates.sort(key=lambda c: (-c.score, c.symbol))
        return candidates
