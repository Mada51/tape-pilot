"""WatchlistManager coordinating condition/ranking/hybrid sources, slot limits, held protection, and fallback."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, time

from tape_pilot.config import ScreenerConfig, ScreenerMode
from tape_pilot.models.market import ConditionEvent
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.screener.base import (
    MarketSubscriber,
    WatchlistCandidate,
    WatchlistMetadata,
)
from tape_pilot.screener.condition import ConditionSearchScreener
from tape_pilot.screener.ranking import RankingRestScreener

logger = logging.getLogger(__name__)


class WatchlistManager:
    """Manages the active watchlist (default max 8 symbols) and WS 0B/0D subscriptions.

    Guarantees:
    - Supports `condition` (default), `ranking`, and `hybrid` modes from `strategy.yaml`
    - Protects open position symbols from eviction even if they drop out of condition search
    - Enforces clean swap ordering: REMOVE dropped symbols completes BEFORE REG new symbols
    - Falls back automatically to `config.fallback_watchlist` on condition/ranking failure or empty pool
    - Retains intraday `detection_source`, `first_detected_at`, and `reentry_count` per symbol
    """

    def __init__(
        self,
        config: ScreenerConfig,
        *,
        subscriber: MarketSubscriber,
        condition_screener: ConditionSearchScreener | None = None,
        ranking_screener: RankingRestScreener | None = None,
        held_symbols_provider: Callable[[], set[str]] | None = None,
        trade_reentry_provider: Callable[[str], int] | None = None,
    ) -> None:
        self._config = config
        self._subscriber = subscriber
        self._condition_screener = condition_screener
        self._ranking_screener = ranking_screener
        self._held_symbols_provider = held_symbols_provider
        self._trade_reentry_provider = trade_reentry_provider

        self._held_symbols: set[str] = set()
        self._active_watchlist: list[str] = []
        self._metadata: dict[str, WatchlistMetadata] = {}
        self._using_fallback = False
        self._reconcile_lock = asyncio.Lock()

        if self._condition_screener is not None:
            self._condition_screener.set_on_change(self._on_condition_change)

    @property
    def active_watchlist(self) -> list[str]:
        return list(self._active_watchlist)

    @property
    def using_fallback(self) -> bool:
        return self._using_fallback

    @property
    def active_condition_names(self) -> list[str]:
        """Return sorted names of currently registered real-time conditions."""
        if self._condition_screener is None:
            return []
        return sorted(self._condition_screener.registered_conditions)

    @property
    def has_active_conditions(self) -> bool:
        """Return True when at least one real-time condition is currently registered."""
        return bool(
            self._condition_screener is not None
            and self._condition_screener.has_active_conditions
        )

    @property
    def held_symbols(self) -> set[str]:
        combined = set(self._held_symbols)
        if self._held_symbols_provider is not None:
            combined.update(normalize_symbol(s) for s in self._held_symbols_provider() if s.strip())
        return combined

    def reset_daily(self) -> None:
        """Reset intraday reentry counts and prune inactive non-held metadata on KST rollover."""
        protected = self.held_symbols
        active_set = set(self._active_watchlist)
        new_meta: dict[str, WatchlistMetadata] = {}
        for sym, meta in self._metadata.items():
            if sym in protected or sym in active_set or meta.is_active_in_source:
                meta.reentry_count = 0
                new_meta[sym] = meta
        self._metadata = new_meta

    def set_held_symbols(self, symbols: Iterable[str]) -> None:
        """Replace the set of currently held position symbols protected from eviction."""
        self._held_symbols = {normalize_symbol(s) for s in symbols if s.strip()}

    def mark_held(self, symbol: str) -> None:
        norm = normalize_symbol(symbol)
        if norm:
            self._held_symbols.add(norm)

    def unmark_held(self, symbol: str) -> None:
        norm = normalize_symbol(symbol)
        self._held_symbols.discard(norm)

    def get_symbol_metadata(self, symbol: str) -> WatchlistMetadata | None:
        """Return latest intraday metadata (`detection_source`, `first_detected_at`, `reentry_count`)."""
        norm = normalize_symbol(symbol)
        meta = self._metadata.get(norm)
        cond_meta = (
            self._condition_screener.get_symbol_metadata(norm)
            if self._condition_screener is not None
            else None
        )

        chosen: WatchlistMetadata | None
        if self._using_fallback and meta is not None and meta.detection_source == "fallback":
            # Never mask an active fallback symbol with stale inactive condition metadata
            chosen = meta
        elif cond_meta is not None and (
            cond_meta.is_active_in_source or meta is None
        ):
            chosen = cond_meta
        else:
            chosen = meta or cond_meta

        if chosen is None:
            return None

        if self._trade_reentry_provider is not None:
            trade_reentry = max(0, int(self._trade_reentry_provider(norm)))
            if trade_reentry > chosen.reentry_count:
                return WatchlistMetadata(
                    symbol=chosen.symbol,
                    detection_source=chosen.detection_source,
                    first_detected_at=chosen.first_detected_at,
                    last_detected_at=chosen.last_detected_at,
                    reentry_count=trade_reentry,
                    priority=chosen.priority,
                    score=chosen.score,
                    is_active_in_source=chosen.is_active_in_source,
                )
        return chosen

    async def _on_condition_change(self, event: ConditionEvent) -> None:
        """React immediately when a real-time condition event (SNAPSHOT/I/D) arrives."""
        del event
        if self._config.mode in (ScreenerMode.CONDITION, ScreenerMode.HYBRID):
            candidates = (
                self._condition_screener.get_candidates()
                if self._condition_screener is not None
                else []
            )
            # Only trigger fallback during realtime updates when no conditions are active and an error occurred
            allow_fallback = bool(
                self._condition_screener is not None
                and self._condition_screener.last_error
                and not self._condition_screener.has_active_conditions
            )
            await self.reconcile(candidates, allow_fallback=allow_fallback)

    async def refresh(self, now_kst: time | None = None) -> list[str]:
        """Refresh active providers according to `screener.mode` and sync WS subscriptions."""
        candidates: list[WatchlistCandidate] = []
        source_failed = False
        has_active_conditions = False

        if self._config.mode in (ScreenerMode.CONDITION, ScreenerMode.HYBRID):
            if self._condition_screener is None:
                source_failed = True
            else:
                cond_ok = await self._condition_screener.sync_active_conditions(now_kst=now_kst)
                has_active_conditions = self._condition_screener.has_active_conditions
                if not cond_ok and not has_active_conditions:
                    source_failed = True
                candidates.extend(self._condition_screener.get_candidates())

        if self._config.mode in (ScreenerMode.RANKING, ScreenerMode.HYBRID):
            if self._ranking_screener is None:
                if self._config.mode == ScreenerMode.RANKING:
                    source_failed = True
            else:
                ranking_candidates = await self._ranking_screener.refresh(now_kst=now_kst)
                if self._ranking_screener.last_error:
                    source_failed = True
                candidates.extend(ranking_candidates)

        if has_active_conditions and not candidates:
            logger.debug(
                "Real-time conditions active (%s) with empty candidate pool; "
                "waiting for live matches without activating fallback_watchlist",
                self.active_condition_names,
            )

        allow_fallback = (not has_active_conditions) and (
            source_failed or (len(candidates) == 0)
        )
        return await self.reconcile(candidates, allow_fallback=allow_fallback)

    async def reconcile(
        self,
        candidates: list[WatchlistCandidate],
        *,
        allow_fallback: bool = True,
    ) -> list[str]:
        """Select final watchlist symbols (protecting held positions) and update WS subscriptions."""
        async with self._reconcile_lock:
            now_ts = datetime.now(UTC)
            protected_held = sorted(self.held_symbols)
            max_slots = self._config.max_watchlist_size

            # Deduplicate candidates keeping highest priority (lowest number), then highest score
            dedup: dict[str, WatchlistCandidate] = {}
            for cand in candidates:
                existing = dedup.get(cand.symbol)
                if existing is None or (cand.priority, -cand.score) < (
                    existing.priority,
                    -existing.score,
                ):
                    dedup[cand.symbol] = cand

            sorted_candidates = sorted(
                dedup.values(),
                key=lambda c: (
                    c.priority,
                    -c.reentry_count,
                    -c.score,
                    -c.last_detected_at.timestamp(),
                    c.symbol,
                ),
            )

            # Update unified metadata store from fresh candidates
            for cand in sorted_candidates:
                prev = self._metadata.get(cand.symbol)
                first_ts = prev.first_detected_at if prev is not None else cand.first_detected_at
                self._metadata[cand.symbol] = WatchlistMetadata(
                    symbol=cand.symbol,
                    detection_source=cand.detection_source,
                    first_detected_at=first_ts,
                    last_detected_at=cand.last_detected_at,
                    reentry_count=max(cand.reentry_count, prev.reentry_count if prev else 0),
                    priority=cand.priority,
                    score=cand.score,
                    is_active_in_source=True,
                )

            # 1. Held positions always retain slots (never evicted even if > max_slots)
            target_symbols: list[str] = list(protected_held)
            target_set: set[str] = set(target_symbols)

            # 2. Fill remaining slots up to max_watchlist_size from live candidates
            for cand in sorted_candidates:
                if len(target_symbols) >= max_slots:
                    break
                if cand.symbol not in target_set:
                    target_symbols.append(cand.symbol)
                    target_set.add(cand.symbol)

            # 3. Fallback safety net ONLY when no real-time conditions are registered and pool failed/empty
            if not sorted_candidates and allow_fallback and not self.has_active_conditions:
                self._using_fallback = True
                logger.warning(
                    "Screener candidate pool empty/failed; activating fallback_watchlist (%s)",
                    self._config.fallback_watchlist,
                )
                for fb_sym in self._config.fallback_watchlist:
                    if len(target_symbols) >= max_slots:
                        break
                    norm = normalize_symbol(fb_sym)
                    if norm and norm not in target_set:
                        target_symbols.append(norm)
                        target_set.add(norm)
                        prev_meta = self._metadata.get(norm)
                        first_ts = (
                            prev_meta.first_detected_at
                            if prev_meta is not None and prev_meta.detection_source == "fallback"
                            else now_ts
                        )
                        self._metadata[norm] = WatchlistMetadata(
                            symbol=norm,
                            detection_source="fallback",
                            first_detected_at=first_ts,
                            last_detected_at=now_ts,
                            reentry_count=prev_meta.reentry_count if prev_meta is not None else 0,
                            priority=99,
                            score=0.0,
                            is_active_in_source=True,
                        )
            else:
                self._using_fallback = False
                stale_fallback_syms = [
                    sym
                    for sym, meta in self._metadata.items()
                    if meta.detection_source == "fallback" and sym not in target_set
                ]
                for sym in stale_fallback_syms:
                    self._metadata.pop(sym, None)

            # Mark symbols no longer in candidate pool as inactive in source
            active_cand_set = set(dedup.keys())
            for sym, meta in self._metadata.items():
                if meta.detection_source != "fallback":
                    meta.is_active_in_source = sym in active_cand_set

            current_set = set(self._active_watchlist)
            removed = sorted(current_set - target_set)
            added = sorted(target_set - current_set)

            # Critical invariant: REMOVE old subscriptions strictly BEFORE REG new subscriptions
            if removed:
                await self._subscriber.unsubscribe_symbols(removed)
            if added:
                await self._subscriber.subscribe_symbols(added)

            self._active_watchlist = target_symbols
            return list(self._active_watchlist)
