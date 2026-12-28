"""Stage-1 deterministic local trigger engine gating Stage-2 LLM calls."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone

from tape_pilot.config import StrategyConfig
from tape_pilot.models.decision import TriggerEvent, TriggerType
from tape_pilot.models.market import FeatureSnapshot, MarketRegimeState, SupplyStatus
from tape_pilot.models.order import Position, PositionState
from tape_pilot.models.symbol import normalize_symbol

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))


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
class _SymbolTradeHistory:
    """Intraday per-symbol trade entry/exit counts and last exit timestamp (survives watchlist churn)."""

    entry_count: int = 0
    exit_count: int = 0
    last_exit_at: datetime | None = None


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
        self._trade_history: dict[str, _SymbolTradeHistory] = {}
        self._daily_entry_count: int = 0
        self._active_trade_date: date | None = None

    @property
    def strategy(self) -> StrategyConfig:
        return self._strategy

    @property
    def active_trade_date(self) -> date | None:
        """Return the KST trade date currently tracked by intraday counters."""
        return self._active_trade_date

    @property
    def daily_entry_count(self) -> int:
        """Return total intraday position entries opened across all symbols."""
        return self._daily_entry_count

    def reset_daily(self, *, trade_date: date | None = None) -> None:
        """Reset all intraday entry counts, reentry histories, and cooldown timers."""
        self._daily_entry_count = 0
        self._trade_history.clear()
        for st in self._states.values():
            st.first_entry_evaluated = False
            st.last_entry_trigger_at = None
            st.last_position_review_at = None
            st.last_urgent_review_at = None
        self._active_trade_date = trade_date

    def ensure_trade_date(self, current_kst_date: date) -> bool:
        """Roll over intraday counters when the KST calendar date advances.

        Returns True if a reset occurred, False if unchanged or initialized for the first time.
        """
        if self._active_trade_date is None:
            self._active_trade_date = current_kst_date
            return False
        if current_kst_date != self._active_trade_date:
            logger.info(
                "TriggerEngine KST date rollover: %s -> %s (resetting daily counters)",
                self._active_trade_date.isoformat(),
                current_kst_date.isoformat(),
            )
            self.reset_daily(trade_date=current_kst_date)
            return True
        return False

    def set_daily_entry_count(
        self,
        count: int,
        *,
        trade_date: date | None = None,
        force: bool = False,
    ) -> None:
        """Initialize or restore intraday entry count (e.g. from SQLite on mid-day restart)."""
        if trade_date is not None:
            if self._active_trade_date is not None and trade_date != self._active_trade_date:
                self.reset_daily(trade_date=trade_date)
            else:
                self._active_trade_date = trade_date
        normalized = max(0, int(count))
        if force:
            self._daily_entry_count = normalized
        else:
            self._daily_entry_count = max(self._daily_entry_count, normalized)

    def restore_symbol_exit_stats(
        self,
        stats: dict[str, tuple[int, datetime | None]],
    ) -> None:
        """Restore same-KST-day per-symbol exit counts and last exit timestamps from SQLite."""
        for sym, (exit_cnt, last_exit_at) in stats.items():
            norm = normalize_symbol(sym)
            if not norm:
                continue
            cnt = max(0, int(exit_cnt))
            if cnt == 0 and last_exit_at is None:
                continue
            self._trade_history[norm] = _SymbolTradeHistory(
                entry_count=cnt,
                exit_count=cnt,
                last_exit_at=last_exit_at,
            )

    def register_symbol(self, symbol: str, *, subscribed_at: datetime | None = None) -> None:
        """Record when a symbol's 0B/0D subscription started for 5s warmup tracking."""
        norm = normalize_symbol(symbol)
        ts = subscribed_at or datetime.now(UTC)
        if norm not in self._states:
            self._states[norm] = _SymbolTriggerState(subscribed_at=ts)

    def unregister_symbol(self, symbol: str) -> None:
        """Drop per-symbol trigger state when removed from watchlist (retains intraday trade history)."""
        self._states.pop(normalize_symbol(symbol), None)

    def reset_position_timers(self, symbol: str) -> None:
        """Reset held-position periodic/urgent timers when a position opens or closes."""
        st = self._states.get(normalize_symbol(symbol))
        if st is not None:
            st.last_position_review_at = None
            st.last_urgent_review_at = None

    def record_position_opened(
        self,
        symbol: str,
        *,
        opened_at: datetime | None = None,
    ) -> int:
        """Record a completed position entry and return the symbol's current intraday reentry count."""
        if opened_at is not None:
            ts_utc = opened_at if opened_at.tzinfo is not None else opened_at.replace(tzinfo=UTC)
            self.ensure_trade_date(ts_utc.astimezone(_KST).date())
        norm = normalize_symbol(symbol)
        hist = self._trade_history.setdefault(norm, _SymbolTradeHistory())
        hist.entry_count += 1
        self._daily_entry_count += 1
        self.reset_position_timers(norm)
        return max(0, hist.entry_count - 1)

    def record_position_closed(
        self,
        symbol: str,
        *,
        closed_at: datetime | None = None,
    ) -> int:
        """Record any position exit to enforce post_exit_cooldown_sec and max_reentries_per_symbol."""
        ts = closed_at or datetime.now(UTC)
        ts_utc = ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)
        if closed_at is not None:
            self.ensure_trade_date(ts_utc.astimezone(_KST).date())
        norm = normalize_symbol(symbol)
        hist = self._trade_history.setdefault(norm, _SymbolTradeHistory())
        hist.exit_count += 1
        hist.last_exit_at = ts_utc
        self.reset_position_timers(norm)
        return hist.exit_count

    def get_trade_reentry_count(self, symbol: str) -> int:
        """Return intraday trade re-entry count (0 before/during 1st trade, 1 after 1st exit, etc.)."""
        hist = self._trade_history.get(normalize_symbol(symbol))
        if hist is None:
            return 0
        return max(0, max(hist.entry_count - 1, hist.exit_count))

    def get_last_exit_at(self, symbol: str) -> datetime | None:
        """Return the timestamp of the symbol's most recent position exit, if any."""
        hist = self._trade_history.get(normalize_symbol(symbol))
        return hist.last_exit_at if hist is not None else None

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
        has_pending_buy: bool = False,
        has_pending_sell: bool = False,
        now: datetime | None = None,
        now_kst: time | None = None,
        daily_trade_count: int | None = None,
    ) -> TriggerEvaluation:
        """Evaluate whether a symbol snapshot should invoke the Stage-2 LLM."""
        ref = now or snapshot.timestamp or datetime.now(UTC)
        ref_utc = ref if ref.tzinfo is not None else ref.replace(tzinfo=UTC)
        ref_kst_dt = ref_utc.astimezone(_KST)
        self.ensure_trade_date(ref_kst_dt.date())
        ref_kst = now_kst or ref_kst_dt.time()
        state = self._get_or_init_state(snapshot, ref_utc)

        prev_bid_3 = state.prev_bid_total_3
        current_bid_3 = snapshot.orderbook.bid_total_3
        try:
            if has_pending_buy:
                reason = "pending_buy_order_in_progress"
                logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
                return TriggerEvaluation(triggered=False, block_reason=reason)
            if has_pending_sell:
                reason = "pending_sell_order_in_progress"
                logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
                return TriggerEvaluation(triggered=False, block_reason=reason)
            if position is not None:
                return self._evaluate_held_position(
                    snapshot=snapshot,
                    position=position,
                    state=state,
                    prev_bid_3=prev_bid_3,
                    now=ref_utc,
                )
            effective_daily_trades = (
                self._daily_entry_count if daily_trade_count is None else daily_trade_count
            )
            return self._evaluate_entry(
                snapshot=snapshot,
                state=state,
                now=ref_utc,
                now_kst=ref_kst,
                daily_trade_count=effective_daily_trades,
            )
        finally:
            if current_bid_3 > 0:
                state.prev_bid_total_3 = current_bid_3

    def _evaluate_entry(
        self,
        *,
        snapshot: FeatureSnapshot,
        state: _SymbolTriggerState,
        now: datetime,
        now_kst: time,
        daily_trade_count: int,
    ) -> TriggerEvaluation:
        cfg = self._strategy.triggers
        risk = self._strategy.risk
        preset_cfg = self._strategy.active_trigger_preset
        ob = snapshot.orderbook
        flow = snapshot.trade_flow
        px = snapshot.price_context
        norm = normalize_symbol(snapshot.symbol)

        # --- Entry Pre-Gates (any match skips LLM call + logs block reason) ---
        if (
            not self._strategy.screener.allow_fallback_trading
            and snapshot.detection_source == "fallback"
        ):
            reason = "fallback_trading_disabled(detection_source=fallback)"
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        regime_cfg = self._strategy.market_regime
        if (
            regime_cfg.enabled
            and snapshot.market_regime is not None
            and not snapshot.market_regime.is_stale
            and snapshot.market_regime.regime == MarketRegimeState.RISK_OFF
        ):
            chg5 = snapshot.market_regime.regime_5m_change_pct
            chg5_str = f"{chg5:+.2f}%" if chg5 is not None else "n/a"
            reason = (
                f"market_regime_risk_off(5m={chg5_str}, src={snapshot.market_regime.source})"
            )
            logger.info("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        supply_cfg = self._strategy.program_supply
        supply = snapshot.program_supply
        if (
            supply_cfg.enabled
            and supply_cfg.block_on_net_sell_surge
            and supply is not None
            and supply.status == SupplyStatus.AVAILABLE
            and not supply.is_stale
            and supply.program_delta_5m_krw is not None
            and supply.program_delta_5m_krw <= supply_cfg.net_sell_surge_5m_krw
        ):
            delta_eok = supply.program_delta_5m_krw / 100_000_000
            thresh_eok = supply_cfg.net_sell_surge_5m_krw / 100_000_000
            reason = f"program_net_sell_surge(delta_5m={delta_eok:+.1f}억<={thresh_eok:+.1f}억)"
            logger.info("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        blackout = risk.active_blackout_window(now_kst)
        if blackout is not None:
            reason = f"entry_blackout_window({blackout}, now={now_kst.strftime('%H:%M')})"
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if risk.max_daily_trades > 0 and daily_trade_count >= risk.max_daily_trades:
            reason = f"max_daily_trades_reached({daily_trade_count}>={risk.max_daily_trades})"
            logger.info("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        hist = self._trade_history.get(norm)
        trade_reentries = self.get_trade_reentry_count(norm)
        if hist is not None and hist.exit_count > cfg.max_reentries_per_symbol:
            reason = (
                f"max_reentries_reached(reentries={hist.exit_count - 1}>="
                f"max={cfg.max_reentries_per_symbol})"
            )
            logger.info("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if hist is not None and hist.last_exit_at is not None:
            since_exit = max(0.0, (now - hist.last_exit_at).total_seconds())
            if since_exit < cfg.post_exit_cooldown_sec:
                reason = (
                    f"post_exit_cooldown(elapsed={since_exit:.1f}s<"
                    f"{cfg.post_exit_cooldown_sec:.0f}s)"
                )
                logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
                return TriggerEvaluation(triggered=False, block_reason=reason)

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

        candles = snapshot.candles
        if (
            cfg.max_last_1m_upper_wick_ratio > 0.0
            and candles.last_1m_upper_wick_ratio is not None
            and candles.last_1m_upper_wick_ratio >= cfg.max_last_1m_upper_wick_ratio
        ):
            reason = (
                f"last_1m_upper_wick(ratio={candles.last_1m_upper_wick_ratio:.2f}>="
                f"{cfg.max_last_1m_upper_wick_ratio:.2f})"
            )
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        if (
            cfg.min_last_1m_body_pct < 0.0
            and candles.last_1m_body_pct is not None
            and candles.last_1m_body_pct <= cfg.min_last_1m_body_pct
        ):
            reason = (
                f"last_1m_bearish_body(body={candles.last_1m_body_pct:+.2f}%<="
                f"{cfg.min_last_1m_body_pct:+.2f}%)"
            )
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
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

        # --- Entry Firing Conditions (all 4 must hold; fast-track enforces stricter VWAP/flow bar) ---
        is_fast_track = not state.first_entry_evaluated
        min_buy_ratio = (
            max(preset_cfg.min_buy_vol_ratio_10s, cfg.fast_track_min_buy_vol_ratio_10s)
            if is_fast_track
            else preset_cfg.min_buy_vol_ratio_10s
        )
        if flow.buy_vol_ratio_10s < min_buy_ratio:
            return TriggerEvaluation(
                triggered=False,
                block_reason=(
                    f"low_buy_ratio_10s({flow.buy_vol_ratio_10s:.2f}<{min_buy_ratio})"
                ),
            )

        if is_fast_track:
            if px.vwap_deviation_pct < cfg.fast_track_min_vwap_gap_pct:
                return TriggerEvaluation(
                    triggered=False,
                    block_reason=(
                        f"fast_track_weak_vwap_gap(vwap_gap={px.vwap_deviation_pct:.2f}%<"
                        f"{cfg.fast_track_min_vwap_gap_pct}%)"
                    ),
                )
            min_ft_strength = max(
                preset_cfg.min_exec_strength_10s,
                cfg.fast_track_min_exec_strength_10s,
            )
            if flow.exec_strength_10s < min_ft_strength:
                return TriggerEvaluation(
                    triggered=False,
                    block_reason=(
                        f"fast_track_weak_exec_strength(str_10s={flow.exec_strength_10s:.1f}<"
                        f"{min_ft_strength})"
                    ),
                )
        else:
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

        effective_reentry = max(snapshot.reentry_count, trade_reentries)
        event_snapshot = (
            snapshot.model_copy(update={"reentry_count": effective_reentry})
            if effective_reentry != snapshot.reentry_count
            else snapshot
        )

        return TriggerEvaluation(
            triggered=True,
            event=TriggerEvent(
                symbol=snapshot.symbol,
                trigger_type=trigger_type,
                reason=trigger_reason,
                snapshot=event_snapshot,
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

        # Never fire LLM exit triggers while position is already CLOSING or CLOSED
        if position.state != PositionState.OPEN:
            reason = f"position_not_open(state={position.state.value})"
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        # Minimum hold grace period for ALL LLM exit triggers (0ms PositionMonitor TP/SL/Trailing stays active)
        opened_ref = (
            position.opened_at
            if position.opened_at.tzinfo is not None
            else position.opened_at.replace(tzinfo=UTC)
        )
        held_sec = max(0.0, (now - opened_ref).total_seconds())
        if held_sec < cfg.min_hold_sec_for_llm_exit:
            reason = f"min_hold_grace(held={held_sec:.1f}s<{cfg.min_hold_sec_for_llm_exit:.0f}s)"
            logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
            return TriggerEvaluation(triggered=False, block_reason=reason)

        # --- Urgent Held-Position Triggers (minimum 5s debounce) ---
        urgent_type: TriggerType | None = None
        urgent_reason = ""

        cur_px = float(px.last_price or ob.best_bid or 0)
        pnl_pct = position.unrealized_pnl_pct(cur_px) if cur_px > 0 else 0.0
        in_loss = cur_px > 0 and pnl_pct < 0.0
        peak_dd_pct = position.drawdown_from_peak_pct(cur_px) if cur_px > 0 else 0.0
        pulling_back_from_peak = (
            cur_px > 0
            and cur_px < position.high_water_mark
            and peak_dd_pct >= cfg.urgent_sell_peak_drawdown_pct
        )

        if (
            flow.buy_vol_ratio_10s <= cfg.urgent_sell_buy_ratio_threshold
            and flow.ticks_per_sec_10s >= cfg.urgent_sell_min_tps_10s
            and (in_loss or pulling_back_from_peak)
        ):
            urgent_type = TriggerType.POSITION_SELL_SURGE
            urgent_reason = (
                f"urgent_sell_surge(buy_ratio_10s={flow.buy_vol_ratio_10s:.2f}"
                f"<={cfg.urgent_sell_buy_ratio_threshold}, "
                f"tps={flow.ticks_per_sec_10s:.1f}>={cfg.urgent_sell_min_tps_10s}, "
                f"pnl={pnl_pct:+.2f}%, dd=-{peak_dd_pct:.2f}%)"
            )
        elif (
            px.vwap > 0
            and px.vwap_deviation_pct <= cfg.urgent_vwap_break_pct
            and cur_px > 0
            and pnl_pct <= cfg.urgent_vwap_break_min_loss_pct
        ):
            urgent_type = TriggerType.POSITION_VWAP_BREAK
            urgent_reason = (
                f"urgent_vwap_breakdown(vwap_gap={px.vwap_deviation_pct:.2f}%<="
                f"{cfg.urgent_vwap_break_pct:.2f}%, pnl={pnl_pct:+.2f}%<="
                f"{cfg.urgent_vwap_break_min_loss_pct:.2f}%)"
            )
        elif prev_bid_3 is not None and prev_bid_3 > 0 and ob.bid_total_3 >= 0:
            drop_pct = ((prev_bid_3 - ob.bid_total_3) / prev_bid_3) * 100.0
            if drop_pct >= cfg.urgent_bid_top3_drop_pct:
                urgent_type = TriggerType.POSITION_BID_DROP
                urgent_reason = (
                    f"urgent_bid_top3_drop({prev_bid_3}->{ob.bid_total_3}, -{drop_pct:.1f}%)"
                )

        effective_reentry = max(
            snapshot.reentry_count,
            self.get_trade_reentry_count(snapshot.symbol),
        )
        event_snapshot = (
            snapshot.model_copy(update={"reentry_count": effective_reentry})
            if effective_reentry != snapshot.reentry_count
            else snapshot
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
                    snapshot=event_snapshot,
                    triggered_at=now,
                ),
            )

        # --- Regular Periodic Position Review (90s; skip noise band unless held >= time_stop_sec) ---
        last_ref = state.last_position_review_at or opened_ref
        since_review = (now - last_ref).total_seconds()
        if since_review >= cfg.position_review_interval_seconds:
            in_noise_band = (
                cur_px > 0
                and cfg.periodic_noise_min_pnl_pct < pnl_pct < cfg.periodic_noise_max_pnl_pct
            )
            if in_noise_band and held_sec < cfg.time_stop_sec:
                reason = (
                    f"periodic_noise_band(pnl={pnl_pct:+.2f}% in "
                    f"({cfg.periodic_noise_min_pnl_pct:+.2f}%, {cfg.periodic_noise_max_pnl_pct:+.2f}%), "
                    f"held={held_sec:.0f}s<{cfg.time_stop_sec:.0f}s)"
                )
                logger.debug("[%s] Trigger blocked: %s", snapshot.symbol, reason)
                return TriggerEvaluation(triggered=False, block_reason=reason)

            state.last_position_review_at = now
            return TriggerEvaluation(
                triggered=True,
                event=TriggerEvent(
                    symbol=snapshot.symbol,
                    trigger_type=TriggerType.POSITION_PERIODIC,
                    reason=f"periodic_position_review(elapsed={since_review:.1f}s, held={held_sec:.0f}s)",
                    snapshot=event_snapshot,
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
