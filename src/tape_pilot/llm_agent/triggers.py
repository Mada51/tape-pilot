"""Stage-1 deterministic local trigger engine gating Stage-2 LLM calls."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from tape_pilot.config import StrategyConfig
from tape_pilot.models.decision import TriggerEvent, TriggerType
from tape_pilot.models.market import FeatureSnapshot
from tape_pilot.models.order import Position
from tape_pilot.models.symbol import normalize_symbol

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _SymbolTriggerState:
    """Per-symbol local trigger timing and liquidity baseline state."""

    subscribed_at: datetime
    first_entry_evaluated: bool = False
    last_entry_trigger_at: datetime | None = None
    last_position_review_at: datetime | None = None
    last_urgent_review_at: datetime | None = None
    prev_bid_total_3: int | None = None


@dataclass(slots=True)
class TriggerEvaluation:
    """Outcome of Stage-1 local trigger evaluation."""

    triggered: bool
    event: TriggerEvent | None = None
    block_reason: str | None = None
    is_fast_track: bool = False


class TriggerEngine:
    """Local 2-stage trigger engine filtering noise and fake breakouts before LLM calls.

    All thresholds are sourced from `StrategyConfig.triggers` and its active personality
    preset (`aggressive` / `neutral` / `conservative`).
    """

    def __init__(self, strategy: StrategyConfig) -> None:
        self._strategy = strategy
        self._states: dict[str, _SymbolTriggerState] = {}

    @property
    def strategy(self) -> StrategyConfig:
        return self._strategy

    def register_symbol(self, symbol: str, *, subscribed_at: datetime | None = None) -> None:
        """Record when a symbol's 0B/0D subscription started for 5s warmup tracking."""
        norm = normalize_symbol(symbol)
        ts = subscribed_at or datetime.now(UTC)
        if norm not in self._states:
            self._states[norm] = _SymbolTriggerState(subscribed_at=ts)

    def unregister_symbol(self, symbol: str) -> None:
        """Drop per-symbol trigger state when removed from watchlist."""
        self._states.pop(normalize_symbol(symbol), None)

    def reset_position_timers(self, symbol: str) -> None:
        """Reset held-position periodic/urgent timers when a position opens or closes."""
        st = self._states.get(normalize_symbol(symbol))
        if st is not None:
            st.last_position_review_at = None
            st.last_urgent_review_at = None

    def _get_or_init_state(self, snapshot: FeatureSnapshot, now: datetime) -> _SymbolTriggerState:
        norm = normalize_symbol(snapshot.symbol)
        state = self._states.get(norm)
        if state is None:
            inferred_start = now - timedelta(seconds=max(0.0, snapshot.trade_flow.window_span_sec))
            state = _SymbolTriggerState(subscribed_at=inferred_start)
            self._states[norm] = state
        return state

    def evaluate(
        self,
        snapshot: FeatureSnapshot,
        *,
        position: Position | None = None,
        now: datetime | None = None,
    ) -> TriggerEvaluation:
        """Evaluate whether a symbol snapshot should invoke the Stage-2 LLM."""
        ref = now or snapshot.timestamp or datetime.now(UTC)
        state = self._get_or_init_state(snapshot, ref)

        prev_bid_3 = state.prev_bid_total_3
        current_bid_3 = snapshot.orderbook.bid_total_3
        try:
            if position is not None:
                return self._evaluate_held_position(
                    snapshot=snapshot,
                    position=position,
                    state=state,
                    prev_bid_3=prev_bid_3,
                    now=ref,
                )
            return self._evaluate_entry(snapshot=snapshot, state=state, now=ref)
        finally:
            if current_bid_3 > 0:
                state.prev_bid_total_3 = current_bid_3

    def _evaluate_entry(
        self,
        *,
        snapshot: FeatureSnapshot,
        state: _SymbolTriggerState,
        now: datetime,
    ) -> TriggerEvaluation:
        cfg = self._strategy.triggers
        preset_cfg = self._strategy.active_trigger_preset
        ob = snapshot.orderbook
        flow = snapshot.trade_flow
        px = snapshot.price_context

        # --- Entry Pre-Gates (any match skips LLM call + logs block reason) ---
        warmup_elapsed = max(0.0, (now - state.subscribed_at).total_seconds())
        if warmup_elapsed < cfg.warmup_seconds or flow.tick_count_10s < cfg.min_ticks_10s:
            reason = (
                f"warmup_or_low_ticks(warmup={warmup_elapsed:.1f}s<{cfg.warmup_seconds}s "
                f"or ticks_10s={flow.tick_count_10s}<{cfg.min_ticks_10s})"
            )
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if ob.spread_ticks > cfg.max_spread_ticks:
            reason = f"wide_spread(spread_ticks={ob.spread_ticks}>{cfg.max_spread_ticks})"
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if (
            px.vwap_deviation_pct < cfg.min_vwap_gap_pct
            or px.vwap_deviation_pct > cfg.max_vwap_gap_pct
        ):
            reason = (
                f"vwap_gap_out_of_range(vwap_gap={px.vwap_deviation_pct:.2f}% "
                f"not in [{cfg.min_vwap_gap_pct}, {cfg.max_vwap_gap_pct}])"
            )
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if (
            ob.bid_ask_ratio_5 > cfg.fake_bid_ask_ratio_threshold
            and flow.buy_vol_ratio_10s < cfg.fake_buy_ratio_threshold
        ):
            reason = (
                f"fake_bid_wall_wash(bid_ask_ratio={ob.bid_ask_ratio_5:.2f}>"
                f"{cfg.fake_bid_ask_ratio_threshold} and "
                f"buy_ratio_10s={flow.buy_vol_ratio_10s:.2f}<{cfg.fake_buy_ratio_threshold})"
            )
            logger.info("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if (
            snapshot.detected_elapsed_sec > cfg.stale_elapsed_seconds
            and px.from_high_1m_pct <= cfg.stale_from_high_1m_pct
        ):
            reason = (
                f"stale_faded(elapsed={snapshot.detected_elapsed_sec:.0f}s>"
                f"{cfg.stale_elapsed_seconds:.0f}s and "
                f"from_high_1m={px.from_high_1m_pct:.2f}%<={cfg.stale_from_high_1m_pct}%)"
            )
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if state.last_entry_trigger_at is not None:
            since_last = (now - state.last_entry_trigger_at).total_seconds()
            if since_last < preset_cfg.entry_cooldown_seconds:
                reason = (
                    f"entry_cooldown(elapsed={since_last:.1f}s<"
                    f"{preset_cfg.entry_cooldown_seconds}s)"
                )
                logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
                return TriggerEvaluation(triggered=False, block_reason=reason)

        # --- Entry Firing Conditions (all 4 must hold) ---
        if flow.buy_vol_ratio_10s < preset_cfg.min_buy_vol_ratio_10s:
            return TriggerEvaluation(
                triggered=False,
                block_reason=(
                    f"low_buy_ratio_10s({flow.buy_vol_ratio_10s:.2f}<"
                    f"{preset_cfg.min_buy_vol_ratio_10s})"
                ),
            )

        strength_ok = (
            flow.exec_strength_10s >= preset_cfg.min_exec_strength_10s
            or flow.exec_strength_diff_10s >= preset_cfg.min_exec_strength_delta_pp
        )
        if not strength_ok:
            return TriggerEvaluation(
                triggered=False,
                block_reason=(
                    f"weak_exec_strength(str_10s={flow.exec_strength_10s:.1f}<"
                    f"{preset_cfg.min_exec_strength_10s} and "
                    f"diff={flow.exec_strength_diff_10s:+.1f}%p<"
                    f"{preset_cfg.min_exec_strength_delta_pp}%p)"
                ),
            )

        if flow.ticks_per_sec_10s < preset_cfg.min_tps_10s:
            return TriggerEvaluation(
                triggered=False,
                block_reason=(
                    f"low_tps_10s({flow.ticks_per_sec_10s:.2f}<{preset_cfg.min_tps_10s})"
                ),
            )

        # After 1m buffer accumulates, additionally require tick acceleration vs 1m average
        if (
            flow.window_span_sec >= self._strategy.market_data.medium_window_seconds
            and flow.tick_acceleration < preset_cfg.min_tick_acceleration
        ):
            return TriggerEvaluation(
                triggered=False,
                block_reason=(
                    f"low_tick_acceleration({flow.tick_acceleration:.2f}<"
                    f"{preset_cfg.min_tick_acceleration})"
                ),
            )

        near_or_breaking_high = (
            px.breakout_1m_high or px.from_high_1m_pct >= preset_cfg.max_from_high_1m_pct
        )
        if not near_or_breaking_high:
            return TriggerEvaluation(
                triggered=False,
                block_reason=(
                    f"below_1m_high_zone(from_high_1m={px.from_high_1m_pct:.2f}%<"
                    f"{preset_cfg.max_from_high_1m_pct}%)"
                ),
            )

        # All entry gates and conditions satisfied!
        is_fast_track = not state.first_entry_evaluated
        state.first_entry_evaluated = True
        state.last_entry_trigger_at = now

        if is_fast_track:
            trigger_type = TriggerType.ENTRY_FAST_TRACK
            trigger_reason = (
                f"fast_track_entry(buy_ratio={flow.buy_vol_ratio_10s:.2f}, "
                f"str10={flow.exec_strength_10s:.1f}, tps={flow.ticks_per_sec_10s:.1f})"
            )
        elif px.breakout_1m_high:
            trigger_type = TriggerType.ENTRY_BREAKOUT
            trigger_reason = (
                f"1m_breakout(buy_ratio={flow.buy_vol_ratio_10s:.2f}, "
                f"str10={flow.exec_strength_10s:.1f}, tps={flow.ticks_per_sec_10s:.1f})"
            )
        else:
            trigger_type = TriggerType.ENTRY_MOMENTUM
            trigger_reason = (
                f"near_1m_high_momentum(from_hi={px.from_high_1m_pct:.2f}%, "
                f"buy_ratio={flow.buy_vol_ratio_10s:.2f})"
            )

        return TriggerEvaluation(
            triggered=True,
            event=TriggerEvent(
                symbol=snapshot.symbol,
                trigger_type=trigger_type,
                reason=trigger_reason,
                snapshot=snapshot,
                triggered_at=now,
            ),
            is_fast_track=is_fast_track,
        )

    def _evaluate_held_position(
        self,
        *,
        snapshot: FeatureSnapshot,
        position: Position,
        state: _SymbolTriggerState,
        prev_bid_3: int | None,
        now: datetime,
    ) -> TriggerEvaluation:
        cfg = self._strategy.triggers
        ob = snapshot.orderbook
        flow = snapshot.trade_flow
        px = snapshot.price_context

        # --- Urgent Held-Position Triggers (minimum 5s debounce) ---
        urgent_type: TriggerType | None = None
        urgent_reason = ""

        if flow.buy_vol_ratio_10s <= cfg.urgent_sell_buy_ratio_threshold:
            urgent_type = TriggerType.POSITION_SELL_SURGE
            urgent_reason = (
                f"urgent_sell_surge(buy_ratio_10s={flow.buy_vol_ratio_10s:.2f}"
                f"<={cfg.urgent_sell_buy_ratio_threshold})"
            )
        elif px.vwap > 0 and px.vwap_deviation_pct < 0.0:
            urgent_type = TriggerType.POSITION_VWAP_BREAK
            urgent_reason = f"urgent_vwap_breakdown(vwap_gap={px.vwap_deviation_pct:.2f}%<0)"
        elif prev_bid_3 is not None and prev_bid_3 > 0 and ob.bid_total_3 >= 0:
            drop_pct = ((prev_bid_3 - ob.bid_total_3) / prev_bid_3) * 100.0
            if drop_pct >= cfg.urgent_bid_top3_drop_pct:
                urgent_type = TriggerType.POSITION_BID_DROP
                urgent_reason = (
                    f"urgent_bid_top3_drop({prev_bid_3}->{ob.bid_total_3}, -{drop_pct:.1f}%)"
                )

        if urgent_type is not None:
            if state.last_urgent_review_at is not None:
                since_urgent = (now - state.last_urgent_review_at).total_seconds()
                if since_urgent < cfg.urgent_debounce_seconds:
                    reason = (
                        f"urgent_debounce({urgent_type.value}, "
                        f"elapsed={since_urgent:.1f}s<{cfg.urgent_debounce_seconds}s)"
                    )
                    logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
                    return TriggerEvaluation(triggered=False, block_reason=reason)

            state.last_urgent_review_at = now
            state.last_position_review_at = now
            return TriggerEvaluation(
                triggered=True,
                event=TriggerEvent(
                    symbol=snapshot.symbol,
                    trigger_type=urgent_type,
                    reason=urgent_reason,
                    snapshot=snapshot,
                    triggered_at=now,
                ),
            )

        # --- Regular Periodic Position Review (every 20s) ---
        last_ref = state.last_position_review_at or position.opened_at
        since_review = (now - last_ref).total_seconds()
        if since_review >= cfg.position_review_interval_seconds:
            state.last_position_review_at = now
            return TriggerEvaluation(
                triggered=True,
                event=TriggerEvent(
                    symbol=snapshot.symbol,
                    trigger_type=TriggerType.POSITION_PERIODIC,
                    reason=f"periodic_position_review(elapsed={since_review:.1f}s)",
                    snapshot=snapshot,
                    triggered_at=now,
                ),
            )

        return TriggerEvaluation(
            triggered=False,
            block_reason=(
                f"position_review_interval(elapsed={since_review:.1f}s<"
                f"{cfg.position_review_interval_seconds}s)"
            ),
        )
