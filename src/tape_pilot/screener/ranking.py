"""REST ranking-based intraday scalping stock screener (ka10032)."""

from __future__ import annotations

import logging
import re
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

# Unambiguous ETF/ETN/SPAC/inverse/leverage keywords excluded anywhere in instrument name
_EXCLUDED_SUBSTRING_KEYWORDS: tuple[str, ...] = (
    "KODEX",
    "TIGER",
    "HANARO",
    "KOSEF",
    "KBSTAR",
    "TIMEFOLIO",
    "WOORI",
    "KIWOOM",
    "ARIRANG",
    "ETF",
    "ETN",
    "스팩",
    "SPAC",
    "인버스",
    "레버리지",
    "REIT",
)

# Short English ETF brand prefixes matched on token boundary so common-stock names are unaffected
_EXCLUDED_BRAND_PREFIXES: tuple[str, ...] = (
    "ACE",
    "RISE",
    "SOL",
    "PLUS",
)

EXCLUDED_NAME_KEYWORDS: tuple[str, ...] = (
    *_EXCLUDED_SUBSTRING_KEYWORDS,
    *_EXCLUDED_BRAND_PREFIXES,
    "리츠",
)

_BRAND_TOKEN_PATTERN = re.compile(
    r"(?:^|[\s(])(?:" + "|".join(_EXCLUDED_BRAND_PREFIXES) + r")(?:$|[\s\d가-힣(])"
)


def is_excluded_instrument(symbol: str, name: str = "") -> bool:
    """Return True if a KRX ranking entry is non-common-stock (non-6-digit, ETF, ETN, SPAC, REIT)."""
    norm = normalize_symbol(symbol)
    if not (len(norm) == 6 and norm.isdigit()):
        return True

    clean_name = name.strip()
    if not clean_name:
        return False

    upper_name = clean_name.upper()
    if any(kw in upper_name for kw in _EXCLUDED_SUBSTRING_KEYWORDS):
        return True
    if _BRAND_TOKEN_PATTERN.search(upper_name):
        return True
    # Match REITs (e.g. SK리츠, 롯데리츠, ESR켄달스퀘어리츠) without filtering 메리츠금융지주
    return clean_name.endswith("리츠") or " 리츠" in clean_name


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
            raw_name = str(
                row.get("stk_nm") or row.get("name") or row.get("hts_kor_isnm") or ""
            )
            if not symbol or symbol in seen or is_excluded_instrument(symbol, raw_name):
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
