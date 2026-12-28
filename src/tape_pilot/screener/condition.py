"""Real-time HTS condition search screener (CNSRLST / CNSRREQ / CNSRCLR / REAL 02)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta, timezone

from tape_pilot.config import ConditionRuleConfig, ScreenerConfig
from tape_pilot.kiwoom.schemas import KIWOOM_CONDITION_EXCHANGE_KRX
from tape_pilot.models.market import ConditionAction, ConditionEvent
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.screener.base import (
    ConditionWSClient,
    ScreenerProvider,
    WatchlistCandidate,
    WatchlistMetadata,
)

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))

ConditionChangeCallback = Callable[[ConditionEvent], Awaitable[None]]


@dataclass(slots=True)
class _SymbolConditionState:
    """Intraday condition lifecycle state for a single normalized symbol."""

    symbol: str
    detection_source: str
    first_detected_at: datetime
    last_detected_at: datetime
    priority: int
    reentry_count: int = 0
    active_conditions: set[str] = field(default_factory=set)
    exited_conditions: set[str] = field(default_factory=set)
    initial_matched: bool = False


class ConditionSearchScreener(ScreenerProvider):
    """Manages named HTS condition search rules and tracks live insert(I)/delete(D) state.

    Key behaviors:
    - Looks up condition seq dynamically by name via KiwoomWSClient (never hardcoded seq)
    - Activates/deactivates conditions automatically according to KST active_from..active_to
    - Distinguishes initial snapshot matches (`is_initial=True`) from real-time I/D events
    - Normalizes all symbols (`A005930` -> `005930`)
    - Tracks `detection_source`, `first_detected_at`, and intraday `reentry_count`
    """

    def __init__(
        self,
        config: ScreenerConfig,
        *,
        ws_client: ConditionWSClient | None = None,
        on_change: ConditionChangeCallback | None = None,
    ) -> None:
        self._config = config
        self._ws_client = ws_client
        self._on_change = on_change

        self._rules_by_name: dict[str, ConditionRuleConfig] = {
            rule.name: rule for rule in config.conditions
        }
        self._registered_conditions: set[str] = set()
        self._states: dict[str, _SymbolConditionState] = {}
        self._initial_event_count = 0
        self._realtime_insert_count = 0
        self._realtime_delete_count = 0
        self._last_error: str | None = None

        if self._ws_client is not None:
            self._ws_client.on_condition(self.handle_condition_event)

    @property
    def registered_conditions(self) -> set[str]:
        return set(self._registered_conditions)

    @property
    def has_active_conditions(self) -> bool:
        """Return True when at least one real-time condition is currently registered."""
        return len(self._registered_conditions) > 0

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def stats(self) -> dict[str, int]:
        return {
            "initial_matches": self._initial_event_count,
            "realtime_inserts": self._realtime_insert_count,
            "realtime_deletes": self._realtime_delete_count,
            "active_symbols": sum(1 for st in self._states.values() if st.active_conditions),
        }

    def reset_daily(self) -> None:
        """Reset daily condition counters and reentry history on KST midnight rollover."""
        self._initial_event_count = 0
        self._realtime_insert_count = 0
        self._realtime_delete_count = 0
        remaining: dict[str, _SymbolConditionState] = {}
        for sym, st in self._states.items():
            if st.active_conditions:
                st.reentry_count = 0
                st.exited_conditions.clear()
                remaining[sym] = st
        self._states = remaining

    def set_on_change(self, callback: ConditionChangeCallback | None) -> None:
        self._on_change = callback

    async def sync_active_conditions(self, now_kst: time | None = None) -> bool:
        """Register in-window conditions and unregister expired ones via single WS session.

        Returns True if condition registration succeeded (or no WS client attached),
        False if any registration failed so caller can activate fallback_watchlist.
        """
        if self._ws_client is None:
            return True

        current_time = now_kst or datetime.now(_KST).time()
        desired_rules = [
            rule for rule in self._config.conditions if rule.is_active_at(current_time)
        ]
        desired_names = {rule.name for rule in desired_rules}

        # Unregister expired conditions first to stay under Kiwoom's 10-condition cap
        expired = sorted(self._registered_conditions - desired_names)
        for cond_name in expired:
            try:
                await self._ws_client.unregister_condition_by_name(cond_name)
            except Exception as exc:
                logger.warning("Failed to unregister expired condition %r: %s", cond_name, exc)
            finally:
                self._registered_conditions.discard(cond_name)
                self._deactivate_condition_symbols(cond_name)

        # Register newly active conditions sorted by priority (1 = highest)
        all_ok = True
        self._last_error = None
        for rule in sorted(desired_rules, key=lambda r: r.priority):
            if rule.name in self._registered_conditions:
                continue
            try:
                await self._ws_client.register_condition_by_name(
                    rule.name,
                    stex_tp=KIWOOM_CONDITION_EXCHANGE_KRX,
                )
                self._registered_conditions.add(rule.name)
                logger.info(
                    "Registered real-time condition %r (window=%s~%s, priority=%d)",
                    rule.name,
                    rule.active_from,
                    rule.active_to,
                    rule.priority,
                )
            except Exception as exc:
                all_ok = False
                self._last_error = f"Condition {rule.name!r} registration failed: {exc}"
                logger.warning("%s", self._last_error)

        return all_ok

    async def stop(self) -> None:
        """Unregister all active conditions cleanly."""
        if self._ws_client is None:
            return
        for cond_name in list(self._registered_conditions):
            try:
                await self._ws_client.unregister_condition_by_name(cond_name)
            except Exception:
                logger.debug("Ignored error unregistering condition %r", cond_name, exc_info=True)
            finally:
                self._registered_conditions.discard(cond_name)

    async def handle_condition_event(self, event: ConditionEvent) -> None:
        """Process initial SNAPSHOT or real-time INSERT(I) / DELETE(D) condition event."""
        symbol = normalize_symbol(event.symbol)
        if not symbol:
            return

        cond_name = event.condition_name
        source_label = f"condition:{cond_name}"
        rule = self._rules_by_name.get(cond_name)
        priority = rule.priority if rule is not None else 10
        now_ts = event.timestamp or datetime.now(UTC)

        state = self._states.get(symbol)

        if event.action == ConditionAction.SNAPSHOT or event.is_initial:
            self._initial_event_count += 1
            if state is None:
                state = _SymbolConditionState(
                    symbol=symbol,
                    detection_source=source_label,
                    first_detected_at=now_ts,
                    last_detected_at=now_ts,
                    priority=priority,
                    reentry_count=0,
                    active_conditions={cond_name},
                    initial_matched=True,
                )
                self._states[symbol] = state
            else:
                state.active_conditions.add(cond_name)
                state.last_detected_at = now_ts
                if priority < state.priority:
                    state.priority = priority
                    state.detection_source = source_label

        elif event.action == ConditionAction.INSERT:
            self._realtime_insert_count += 1
            if state is None:
                state = _SymbolConditionState(
                    symbol=symbol,
                    detection_source=source_label,
                    first_detected_at=now_ts,
                    last_detected_at=now_ts,
                    priority=priority,
                    reentry_count=0,
                    active_conditions={cond_name},
                    initial_matched=False,
                )
                self._states[symbol] = state
            else:
                # Reentry occurs when a symbol previously exited this condition (or all conditions)
                if cond_name in state.exited_conditions and cond_name not in state.active_conditions:
                    state.reentry_count += 1
                state.active_conditions.add(cond_name)
                state.last_detected_at = now_ts
                if priority <= state.priority:
                    state.priority = priority
                    state.detection_source = source_label

        elif event.action == ConditionAction.DELETE:
            self._realtime_delete_count += 1
            if state is not None:
                state.active_conditions.discard(cond_name)
                state.exited_conditions.add(cond_name)

        if self._on_change is not None:
            await self._on_change(event)

    def _deactivate_condition_symbols(self, condition_name: str) -> None:
        for state in self._states.values():
            if condition_name in state.active_conditions:
                state.active_conditions.discard(condition_name)
                state.exited_conditions.add(condition_name)

    def get_candidates(self) -> list[WatchlistCandidate]:
        """Return currently active condition-matched candidates ranked by priority & freshness."""
        active_states = [st for st in self._states.values() if st.active_conditions]
        active_states.sort(
            key=lambda st: (
                st.priority,
                -st.reentry_count,
                -st.last_detected_at.timestamp(),
                st.symbol,
            )
        )
        return [
            WatchlistCandidate(
                symbol=st.symbol,
                detection_source=st.detection_source,
                priority=st.priority,
                score=float(100 - st.priority + st.reentry_count * 5),
                first_detected_at=st.first_detected_at,
                last_detected_at=st.last_detected_at,
                reentry_count=st.reentry_count,
                is_initial=st.initial_matched,
            )
            for st in active_states
        ]

    def get_symbol_metadata(self, symbol: str) -> WatchlistMetadata | None:
        """Return intraday condition metadata for a symbol (retained even after DELETE)."""
        norm = normalize_symbol(symbol)
        st = self._states.get(norm)
        if st is None:
            return None
        return WatchlistMetadata(
            symbol=st.symbol,
            detection_source=st.detection_source,
            first_detected_at=st.first_detected_at,
            last_detected_at=st.last_detected_at,
            reentry_count=st.reentry_count,
            priority=st.priority,
            score=float(100 - st.priority + st.reentry_count * 5),
            is_active_in_source=bool(st.active_conditions),
        )

    async def refresh(self, now_kst: time | None = None) -> list[WatchlistCandidate]:
        """Sync active time-windowed conditions and return current matched candidates."""
        await self.sync_active_conditions(now_kst=now_kst)
        return self.get_candidates()
