"""Unified trading orchestrator & CLI entrypoint for replay, paper, and live modes."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from tape_pilot.config import (
    AppSettings,
    BotMode,
    ExecutionBackend,
    LLMProviderType,
    MarketDataSource,
    ScreenerMode,
    StrategyConfig,
    load_strategy_config,
)
from tape_pilot.dashboard.app import DashboardControls, create_dashboard_app
from tape_pilot.dashboard.optimizer_runner import OptimizerJobManager
from tape_pilot.dashboard.state import DashboardStateStore
from tape_pilot.execution.broker import BaseBroker
from tape_pilot.execution.kiwoom_broker import KiwoomBroker
from tape_pilot.execution.paper_broker import ReplayPaperBroker
from tape_pilot.execution.virtual_broker import VirtualShadowBroker
from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.rate_limiter import PriorityTokenBucketLimiter
from tape_pilot.kiwoom.rest_client import KiwoomRESTClient
from tape_pilot.kiwoom.schemas import WS_TR_ORDERBOOK, WS_TR_TRADE
from tape_pilot.kiwoom.ws_client import KiwoomWSClient
from tape_pilot.llm_agent.agent import LLMDecisionAgent
from tape_pilot.llm_agent.client import BaseLLMProvider, MockLLMClient, create_llm_provider
from tape_pilot.llm_agent.prompts import serialize_multifactor_context
from tape_pilot.llm_agent.triggers import TriggerEngine
from tape_pilot.logging_setup import configure_logging
from tape_pilot.market_data.features import MarketDataEngine
from tape_pilot.market_data.recorder import TickRecorder
from tape_pilot.market_data.regime import MarketRegimeTracker
from tape_pilot.market_data.supply import ProgramSupplyCache
from tape_pilot.models.decision import ActionType, OrderType
from tape_pilot.models.market import (
    CandleFeatures,
    ConditionEvent,
    FeatureSnapshot,
    MarketRegimeSnapshot,
    OrderbookSnapshot,
    ProgramSupplySnapshot,
    SupplyStatus,
    TradeTick,
)
from tape_pilot.models.order import (
    AccountSummary,
    CloseReason,
    FillEvent,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    Position,
    PositionState,
)
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.replay.feed import ReplayFeed, is_regular_market_kst
from tape_pilot.replay.scenarios import generate_default_replay_files
from tape_pilot.risk.manager import RiskManager
from tape_pilot.risk.position_monitor import PositionMonitor
from tape_pilot.screener.base import MarketSubscriber
from tape_pilot.screener.condition import ConditionSearchScreener
from tape_pilot.screener.ranking import RankingRestScreener
from tape_pilot.screener.watchlist import WatchlistManager
from tape_pilot.storage.database import Database
from tape_pilot.storage.exporter import export_daily_journal_csv
from tape_pilot.storage.repository import DailySummary, TradeRepository

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))

_PLACEHOLDER_PREFIXES = ("your_", "replace_", "changeme", "dummy", "example")


def _is_missing_or_placeholder(secret: str) -> bool:
    cleaned = secret.strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    return any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def _resolve_llm_provider(
    settings: AppSettings,
    strategy: StrategyConfig,
    *,
    explicit_provider: BaseLLMProvider | None = None,
) -> BaseLLMProvider:
    """Resolve LLM provider; in offline replay mode gracefully fall back to MockLLMClient if unconfigured."""
    if explicit_provider is not None:
        return explicit_provider

    if settings.bot_mode == BotMode.REPLAY:
        if settings.llm_provider == LLMProviderType.GEMINI and _is_missing_or_placeholder(
            settings.gemini_api_key.get_secret_value()
        ):
            logger.warning(
                "BOT_MODE=replay without a configured GEMINI_API_KEY; falling back to MockLLMClient"
            )
            return MockLLMClient(timeout_seconds=min(settings.llm_timeout_seconds, strategy.llm.timeout_seconds))
        if (
            settings.llm_provider == LLMProviderType.OPENAI_COMPAT
            and not settings.ollama_base_url.strip()
            and _is_missing_or_placeholder(settings.openai_api_key.get_secret_value())
        ):
            logger.warning(
                "BOT_MODE=replay without OPENAI_API_KEY/OLLAMA_BASE_URL; falling back to MockLLMClient"
            )
            return MockLLMClient(timeout_seconds=min(settings.llm_timeout_seconds, strategy.llm.timeout_seconds))

    return create_llm_provider(settings, strategy)


class _OrchestratorSubscriber(MarketSubscriber):
    """Bridges WatchlistManager subscriptions to WS client (live/paper) and TriggerEngine warmup timers."""

    def __init__(
        self,
        *,
        trigger_engine: TriggerEngine,
        now_fn: Any,
        ws_client: KiwoomWSClient | None = None,
    ) -> None:
        self._trigger_engine = trigger_engine
        self._now_fn = now_fn
        self._ws_client = ws_client
        self._subscribed: set[str] = set()

    @property
    def subscribed_symbols(self) -> set[str]:
        return set(self._subscribed)

    async def subscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = (WS_TR_TRADE, WS_TR_ORDERBOOK),
    ) -> None:
        normalized = sorted({normalize_symbol(s) for s in symbols if s.strip()})
        if not normalized:
            return
        if self._ws_client is not None:
            await self._ws_client.subscribe_symbols(normalized, tr_types=tr_types)
        ts = self._now_fn()
        for sym in normalized:
            self._subscribed.add(sym)
            self._trigger_engine.register_symbol(sym, subscribed_at=ts)

    async def unsubscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = (WS_TR_TRADE, WS_TR_ORDERBOOK),
    ) -> None:
        normalized = sorted({normalize_symbol(s) for s in symbols if s.strip()})
        if not normalized:
            return
        if self._ws_client is not None:
            await self._ws_client.unsubscribe_symbols(normalized, tr_types=tr_types)
        for sym in normalized:
            self._subscribed.discard(sym)
            self._trigger_engine.unregister_symbol(sym)


@dataclass(slots=True)
class RunReport:
    """Structured summary returned after an orchestrator run finishes."""

    mode: str
    events_processed: int
    summary: DailySummary
    closed_positions: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    block_counts_by_symbol: dict[str, dict[str, int]] = field(default_factory=dict)
    csv_export_path: Path | None = None
    replay_file_path: Path | None = None
    initial_cash_krw: int = 0
    final_cash_krw: int = 0


def format_replay_report(report: RunReport) -> str:
    """Format a human-readable console summary of replay metrics, source PnL, and LLM reasons."""
    s = report.summary
    lines: list[str] = [
        "=" * 78,
        "  tape-pilot 리플레이 실행 결과 리포트",
        "=" * 78,
        f"  모드: {report.mode} | 리플레이 파일: {report.replay_file_path or '-'}",
        f"  처리 이벤트: {report.events_processed:,}건 | CSV 일지: {report.csv_export_path or '-'}",
        "-" * 78,
        f"  총 거래 수       : {s.trade_count}건 (승 {s.win_count} / 패 {s.loss_count})",
        f"  승률             : {s.win_rate_pct:.2f}%",
        f"  총 실현손익      : {s.total_realized_pnl_krw:+,.0f}원",
        f"  평균 슬리피지    : {s.avg_slippage_bps:+.2f} bps",
        f"  평균 LLM 지연    : {s.avg_llm_latency_ms:.2f} ms (호출 {s.decision_count}건 / 폴백 {s.fallback_count}건)",
    ]
    if report.initial_cash_krw > 0:
        ret_pct = (s.total_realized_pnl_krw / report.initial_cash_krw) * 100.0
        lines.append(
            f"  예수금 변화      : {report.initial_cash_krw:,}원 -> {report.final_cash_krw:,}원 ({ret_pct:+.2f}%)"
        )

    lines.append("-" * 78)
    lines.append("  [detection_source별 손익]")
    if s.pnl_by_source:
        for src, stat in sorted(s.pnl_by_source.items()):
            lines.append(
                f"   - {src:<28} | {stat.trade_count}건 "
                f"(승률 {stat.win_rate_pct:5.1f}%) | {stat.realized_pnl_krw:+,.0f}원"
            )
    else:
        lines.append("   - (체결 완료 거래 없음)")

    lines.append("-" * 78)
    lines.append("  [청산 거래 상세]")
    if report.closed_positions:
        for row in report.closed_positions:
            pnl_krw = float(row.get("realized_pnl_krw") or 0.0)
            pnl_pct = float(row.get("realized_pnl_pct") or 0.0)
            lines.append(
                f"   - {row['symbol']} | {row['detection_source']} | "
                f"{int(round(float(row['entry_price']))):,} -> {int(round(float(row['exit_price']))):,}원 "
                f"x {row['qty']}주 | {row['exit_reason']} | {pnl_krw:+,.0f}원 ({pnl_pct:+.2f}%)"
            )
    else:
        lines.append("   - (청산 포지션 없음)")

    if report.block_counts_by_symbol:
        lines.append("-" * 78)
        lines.append("  [Stage-1 로컬 사전 차단 요약]")
        for sym, counts in sorted(report.block_counts_by_symbol.items()):
            top_items = ", ".join(f"{k}:{v}회" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:3])
            lines.append(f"   - {sym}: {top_items}")

    lines.append("-" * 78)
    lines.append("  [LLM 의사결정 reason 로그]")
    if report.decisions:
        # Show chronologically (oldest first)
        for dec in reversed(report.decisions):
            ts = str(dec.get("created_at") or "")[11:19]
            risk_txt = "APPROVED" if dec.get("risk_approved") else f"REJECTED({dec.get('risk_reject_reason') or '-'})"
            lines.append(
                f"   - [{ts}] {dec['symbol']} | {dec['trigger_type']} | "
                f"{dec['action']} (conf={float(dec['confidence']):.2f}, {float(dec['latency_ms']):.1f}ms) | "
                f"{risk_txt} | {dec['reason']}"
            )
    else:
        lines.append("   - (LLM 호출 없음)")

    lines.append("=" * 78)
    return "\n".join(lines)


class TradingOrchestrator:
    """Unified async orchestrator wiring Screener, MarketData, LLM, Risk, Broker, SQLite, and Dashboard."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        strategy: StrategyConfig,
        llm_provider: BaseLLMProvider | None = None,
        record_ticks: bool = False,
        enable_dashboard: bool | None = None,
        fast_eval: bool = False,
        regular_hours_only: bool = False,
        replay_progress_callback: Callable[[int], None] | None = None,
        replay_file_path: Path | str | None = None,
        replay_speed: float | None = None,
        export_dir: Path | str | None = None,
        housekeeping_interval_seconds: float = 1.0,
        http_client: httpx.AsyncClient | None = None,
        ws_connect_fn: Callable[..., Any] | None = None,
        trade_http_client: httpx.AsyncClient | None = None,
        trade_ws_connect_fn: Callable[..., Any] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings
        self._strategy = strategy
        self._explicit_llm_provider = llm_provider
        self._market_data_source: MarketDataSource = settings.effective_market_data_source(strategy)
        self._execution_backend: ExecutionBackend = strategy.execution.backend
        self._record_ticks = record_ticks or (
            settings.bot_mode in (BotMode.PAPER, BotMode.LIVE)
            and strategy.market_data.record_ticks_in_paper
        )
        self._fast_eval = bool(fast_eval)
        self._regular_hours_only = bool(regular_hours_only)
        self._replay_progress_callback = replay_progress_callback
        self._enable_dashboard = (
            False
            if self._fast_eval
            else (settings.dashboard_enabled if enable_dashboard is None else enable_dashboard)
        )
        self._dashboard_enabled = self._enable_dashboard
        self._replay_file_path = Path(replay_file_path or settings.replay_file_path)
        self._replay_speed = settings.replay_speed if replay_speed is None else max(0.0, replay_speed)
        self._export_dir = Path(export_dir or strategy.execution.export_dir)
        self._housekeeping_interval = max(0.05, housekeeping_interval_seconds)
        self._http_client = http_client
        self._ws_connect_fn = ws_connect_fn
        self._trade_http_client = trade_http_client if trade_http_client is not None else http_client
        self._trade_ws_connect_fn = (
            trade_ws_connect_fn if trade_ws_connect_fn is not None else ws_connect_fn
        )
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))

        # Core runtime components (initialized in setup())
        self._db: Database | None = None
        self._repo: TradeRepository | None = None
        self._llm_provider: BaseLLMProvider | None = None
        self._position_monitor = PositionMonitor(strategy)
        self._risk_manager = RiskManager(strategy)
        self._trigger_engine = TriggerEngine(strategy)
        self._agent: LLMDecisionAgent | None = None

        # Dual-Client Kiwoom stacks (data = Read-Only feed/conditions/supply; trade = orders/00/04)
        # In legacy single-key paper mode, trade_* aliases data_* to honor Kiwoom's 1-WS-per-account limit.
        self._data_auth: KiwoomAuthManager | None = None
        self._data_rate_limiter: PriorityTokenBucketLimiter | None = None
        self._data_rest_client: KiwoomRESTClient | None = None
        self._data_ws_client: KiwoomWSClient | None = None

        self._trade_auth: KiwoomAuthManager | None = None
        self._trade_rate_limiter: PriorityTokenBucketLimiter | None = None
        self._trade_rest_client: KiwoomRESTClient | None = None
        self._trade_ws_client: KiwoomWSClient | None = None

        self._broker: BaseBroker | None = None
        self._recorder: TickRecorder | None = None

        self._condition_screener: ConditionSearchScreener | None = None
        self._ranking_screener: RankingRestScreener | None = None
        self._subscriber: _OrchestratorSubscriber | None = None
        self._watchlist: WatchlistManager | None = None
        self._regime_tracker: MarketRegimeTracker | None = None
        self._supply_cache: ProgramSupplyCache | None = None
        self._market_data: MarketDataEngine | None = None

        self._dashboard_state = DashboardStateStore(
            mode=settings.bot_mode.value,
            preset=strategy.preset.value,
            llm_provider=settings.llm_provider.value,
            llm_model=settings.llm_model,
            market_data_source=self._dashboard_data_source,
            execution_backend=self._dashboard_execution_backend,
            daily_max_loss_pct=strategy.risk.daily_max_loss_pct,
        )
        self._dashboard_app: Any = None
        self._dashboard_server: uvicorn.Server | None = None
        self._dashboard_task: asyncio.Task[None] | None = None
        self._optimizer_manager: OptimizerJobManager | None = None

        self._stop_event = asyncio.Event()
        self._housekeeping_task: asyncio.Task[None] | None = None
        self._in_flight_llm_symbols: set[str] = set()
        self._new_buys_paused = False
        self._eod_close_done = False

        self._account_summary = AccountSummary()
        self._initial_equity_krw = strategy.execution.initial_paper_cash_krw
        self._events_processed = 0
        self._current_event_ts: datetime | None = None
        self._replay_trade_date: date | None = None
        self._active_trade_date: date | None = None
        self._last_highest_persisted: dict[str, float] = {}
        self._block_counts: dict[str, Counter[str]] = {}
        self._last_blocked_persisted_at: dict[tuple[str, str], datetime] = {}
        self._last_screener_refresh_mono: float = 0.0
        self._last_account_sync_mono: float = 0.0
        self._is_started = False
        self._is_closed = False

    @property
    def _dashboard_data_source(self) -> str:
        if self._settings.bot_mode == BotMode.REPLAY:
            return "replay"
        return self._market_data_source.value

    @property
    def _dashboard_execution_backend(self) -> str:
        if self._settings.bot_mode == BotMode.REPLAY:
            return ExecutionBackend.VIRTUAL.value
        if self._settings.bot_mode == BotMode.LIVE:
            return "kiwoom_live"
        return self._execution_backend.value

    @property
    def _should_refresh_dashboard_on_tick(self) -> bool:
        """True only when live dashboard is active and not in fast_eval mode."""
        return self._dashboard_enabled and not self._fast_eval

    @property
    def dashboard_enabled(self) -> bool:
        return self._dashboard_enabled

    @property
    def fast_eval(self) -> bool:
        return self._fast_eval

    # --- Public Properties & Accessors ---

    @property
    def settings(self) -> AppSettings:
        return self._settings

    @property
    def strategy(self) -> StrategyConfig:
        return self._strategy

    @property
    def market_data_source(self) -> MarketDataSource:
        return self._market_data_source

    @property
    def execution_backend(self) -> ExecutionBackend:
        return self._execution_backend

    @property
    def dashboard_state(self) -> DashboardStateStore:
        return self._dashboard_state

    @property
    def dashboard_app(self) -> Any:
        return self._dashboard_app

    @property
    def position_monitor(self) -> PositionMonitor:
        return self._position_monitor

    @property
    def risk_manager(self) -> RiskManager:
        return self._risk_manager

    @property
    def trigger_engine(self) -> TriggerEngine:
        return self._trigger_engine

    @property
    def rate_limiter(self) -> PriorityTokenBucketLimiter | None:
        return self._data_rate_limiter or self._trade_rate_limiter

    @property
    def rest_client(self) -> KiwoomRESTClient | None:
        return self._data_rest_client or self._trade_rest_client

    @property
    def ws_client(self) -> KiwoomWSClient | None:
        return self._data_ws_client or self._trade_ws_client

    @property
    def data_rest_client(self) -> KiwoomRESTClient | None:
        return self._data_rest_client

    @property
    def data_ws_client(self) -> KiwoomWSClient | None:
        return self._data_ws_client

    @property
    def trade_rest_client(self) -> KiwoomRESTClient | None:
        return self._trade_rest_client

    @property
    def trade_ws_client(self) -> KiwoomWSClient | None:
        return self._trade_ws_client

    @property
    def llm_provider(self) -> BaseLLMProvider | None:
        return self._llm_provider

    @property
    def agent(self) -> LLMDecisionAgent | None:
        return self._agent

    @property
    def condition_screener(self) -> ConditionSearchScreener | None:
        return self._condition_screener

    @property
    def ranking_screener(self) -> RankingRestScreener | None:
        return self._ranking_screener

    @property
    def recorder(self) -> TickRecorder | None:
        return self._recorder

    @property
    def regime_tracker(self) -> MarketRegimeTracker | None:
        return self._regime_tracker

    @property
    def supply_cache(self) -> ProgramSupplyCache | None:
        return self._supply_cache

    @property
    def market_data(self) -> MarketDataEngine:
        assert self._market_data is not None
        return self._market_data

    @property
    def watchlist(self) -> WatchlistManager:
        assert self._watchlist is not None
        return self._watchlist

    @property
    def broker(self) -> BaseBroker:
        assert self._broker is not None
        return self._broker

    @property
    def repository(self) -> TradeRepository:
        assert self._repo is not None
        return self._repo

    @property
    def new_buys_paused(self) -> bool:
        return self._new_buys_paused

    def request_stop(self) -> None:
        """Signal the orchestrator loop to stop gracefully."""
        self._stop_event.set()

    @staticmethod
    def _to_kst_date(ts: datetime) -> date:
        utc_ts = ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)
        return utc_ts.astimezone(_KST).date()

    def _now_utc(self) -> datetime:
        if self._settings.bot_mode == BotMode.REPLAY and self._current_event_ts is not None:
            return self._current_event_ts
        now = self._clock()
        return now if now.tzinfo is not None else now.replace(tzinfo=UTC)

    def _now_kst_datetime(self, ref_utc: datetime | None = None) -> datetime:
        base = ref_utc if ref_utc is not None else self._now_utc()
        utc_base = base if base.tzinfo is not None else base.replace(tzinfo=UTC)
        return utc_base.astimezone(_KST)

    def _now_kst_date(self, ref_utc: datetime | None = None) -> date:
        return self._now_kst_datetime(ref_utc).date()

    def _now_kst_time(self, ref_utc: datetime | None = None) -> time:
        return self._now_kst_datetime(ref_utc).time()

    def _effective_summary_trade_date(self, ref_utc: datetime | None = None) -> str | None:
        if self._settings.bot_mode == BotMode.REPLAY:
            return (
                self._replay_trade_date.strftime("%Y-%m-%d")
                if self._replay_trade_date is not None
                else None
            )
        return self._now_kst_date(ref_utc).strftime("%Y-%m-%d")

    # --- Manual Dashboard Controls ---

    async def toggle_pause_buys(self, paused: bool | None = None) -> bool:
        """Pause or resume new BUY entries while keeping PositionMonitor & exits active."""
        self._new_buys_paused = (not self._new_buys_paused) if paused is None else bool(paused)
        self._dashboard_state.set_new_buys_paused(self._new_buys_paused)
        logger.warning(
            "Manual control: new_buys_paused=%s (existing positions still monitored)",
            self._new_buys_paused,
        )
        return self._new_buys_paused

    async def panic_close_all(self) -> dict[str, Any]:
        """Immediately liquidate all OPEN positions using MARKET orders (HIGH priority)."""
        assert self._broker is not None
        closed_symbols: list[str] = []
        errors: dict[str, str] = {}
        pending_buys = self._current_pending_buy_symbols()
        pending_sells = self._current_pending_sell_symbols()

        for sym, pos in list(self._position_monitor.positions.items()):
            if pos.state != PositionState.OPEN or sym in pending_sells or sym in pending_buys:
                continue
            ref_px = self._latest_price_for(sym) or int(round(pos.entry_avg_price))
            intent = self._position_monitor.request_close(
                sym,
                expected_price=max(1, ref_px),
                close_reason=CloseReason.MANUAL,
                order_type=OrderType.MARKET,
                reason="Dashboard Panic Close",
            )
            if intent is None:
                continue
            try:
                await self._submit_intent(intent, ts=self._now_utc())
                closed_symbols.append(sym)
            except Exception as exc:
                if sym not in self._current_pending_sell_symbols():
                    self._position_monitor.revert_closing(sym)
                errors[sym] = str(exc)
                logger.exception("[%s] Panic close failed", sym)

        await self._refresh_dashboard_state(emit=True)
        return {
            "closed_requested": len(closed_symbols),
            "symbols": closed_symbols,
            "errors": errors,
        }

    async def export_daily_csv(self) -> dict[str, Any]:
        """Export daily trade journal CSV immediately and return path + row count."""
        assert self._repo is not None
        trade_date: date | None = (
            self._replay_trade_date
            if self._settings.bot_mode == BotMode.REPLAY
            else self._now_kst_date()
        )
        csv_path = await export_daily_journal_csv(
            self._repo,
            trade_date=trade_date,
            output_dir=self._export_dir,
        )
        # Count exported data rows (excluding header)
        row_count = 0
        with csv_path.open("r", encoding="utf-8-sig") as fp:
            row_count = max(0, sum(1 for _ in fp) - 1)
        self._dashboard_state.set_last_export(path=str(csv_path), row_count=row_count)
        logger.info("Exported daily trade journal CSV: %s (%d rows)", csv_path, row_count)
        return {
            "path": str(csv_path),
            "row_count": row_count,
        }

    # --- Lifecycle: Startup & Shutdown ---

    def _build_kiwoom_stack(
        self,
        *,
        rest_base_url: str,
        ws_url: str,
        app_key: str,
        app_secret: str,
        read_only: bool,
        http_client: httpx.AsyncClient | None,
        ws_connect_fn: Callable[..., Any] | None,
    ) -> tuple[KiwoomAuthManager, PriorityTokenBucketLimiter, KiwoomRESTClient, KiwoomWSClient]:
        auth = KiwoomAuthManager(
            base_url=rest_base_url,
            app_key=app_key,
            app_secret=app_secret,
            timeout_seconds=self._settings.kiwoom_http_timeout_seconds,
            refresh_margin_seconds=self._settings.kiwoom_token_refresh_margin_seconds,
            http_client=http_client,
        )
        limiter = PriorityTokenBucketLimiter(
            rate_per_sec=self._settings.kiwoom_rest_rate_limit_per_sec,
            capacity=self._settings.kiwoom_rest_burst_capacity,
        )
        min_interval = self._strategy.kiwoom.min_request_interval_for_url(rest_base_url)
        rest = KiwoomRESTClient(
            base_url=rest_base_url,
            auth=auth,
            rate_limiter=limiter,
            read_only=read_only,
            min_request_interval_sec=min_interval,
            timeout_seconds=self._settings.kiwoom_http_timeout_seconds,
            http_client=http_client,
        )
        ws = KiwoomWSClient(
            ws_url=ws_url,
            auth=auth,
            read_only=read_only,
            reconnect_base_seconds=self._settings.kiwoom_ws_reconnect_base_seconds,
            reconnect_max_seconds=self._settings.kiwoom_ws_reconnect_max_seconds,
            ping_interval_seconds=self._settings.kiwoom_ws_ping_interval_seconds,
            max_active_conditions=self._strategy.screener.max_active_conditions,
            connect_fn=ws_connect_fn,
        )
        return auth, limiter, rest, ws

    async def setup(self, *, connect_external: bool = True) -> None:
        """Initialize DB, Broker, Screener/Watchlist, LLM, Dashboard, and (optionally) external I/O."""
        if self._is_started:
            return

        mode = self._settings.bot_mode
        if mode in (BotMode.PAPER, BotMode.LIVE):
            self._settings.validate_runtime_credentials(strategy=self._strategy)

        try:
            # 1. SQLite DB initialization (WAL + FK + schema)
            self._db = Database(self._settings.sqlite_db_path)
            await self._db.connect()
            self._repo = TradeRepository(self._db)

            # 2. LLM provider & 2-stage decision agent
            self._llm_provider = _resolve_llm_provider(
                self._settings,
                self._strategy,
                explicit_provider=self._explicit_llm_provider,
            )
            self._agent = LLMDecisionAgent(
                strategy=self._strategy,
                provider=self._llm_provider,
                trigger_engine=self._trigger_engine,
                max_concurrent_calls=min(
                    self._settings.llm_max_concurrent_calls,
                    self._strategy.llm.max_concurrent_calls,
                ),
            )
            self._dashboard_state.update_runtime(
                status_patch={
                    "mode": mode.value,
                    "preset": self._strategy.preset.value,
                    "llm_provider": self._llm_provider.provider_name,
                    "llm_model": self._llm_provider.model,
                    "market_data_source": self._dashboard_data_source,
                    "execution_backend": self._dashboard_execution_backend,
                },
                emit=False,
            )

            # 3. Broker + Kiwoom REST/WS setup (Single-Key Paper, Dual-Client ReadOnly+Paper, or Shadow Virtual)
            if mode == BotMode.REPLAY:
                self._broker = ReplayPaperBroker(
                    strategy=self._strategy,
                    position_monitor=self._position_monitor,
                )
                self._initial_equity_krw = self._strategy.execution.initial_paper_cash_krw
                self._account_summary = await self._broker.get_account_summary()
            elif self._execution_backend == ExecutionBackend.VIRTUAL:
                # Real-time Shadow mode: Read-Only market data client + local 0B/0D virtual broker
                data_rest_url, data_ws_url = self._settings.resolve_data_urls(
                    self._market_data_source
                )
                data_key, data_secret = self._settings.resolve_data_credentials(
                    self._market_data_source
                )
                (
                    self._data_auth,
                    self._data_rate_limiter,
                    self._data_rest_client,
                    self._data_ws_client,
                ) = self._build_kiwoom_stack(
                    rest_base_url=data_rest_url,
                    ws_url=data_ws_url,
                    app_key=data_key,
                    app_secret=data_secret,
                    read_only=True,
                    http_client=self._http_client,
                    ws_connect_fn=self._ws_connect_fn,
                )
                self._broker = VirtualShadowBroker(
                    strategy=self._strategy,
                    position_monitor=self._position_monitor,
                )
                self._initial_equity_krw = self._strategy.execution.initial_paper_cash_krw
                self._account_summary = await self._broker.get_account_summary()
                logger.info(
                    "Shadow virtual mode initialized: data_source=%s (%s, read_only=True), execution=virtual",
                    self._market_data_source.value,
                    data_rest_url,
                )
            else:
                trade_rest_url = self._settings.effective_kiwoom_rest_url
                trade_ws_url = self._settings.effective_kiwoom_ws_url
                primary_key = self._settings.kiwoom_app_key.get_secret_value().strip()
                primary_secret = self._settings.kiwoom_app_secret.get_secret_value().strip()

                data_rest_url, data_ws_url = self._settings.resolve_data_urls(
                    self._market_data_source
                )
                data_key, data_secret = self._settings.resolve_data_credentials(
                    self._market_data_source
                )
                separate_clients = mode == BotMode.PAPER and (
                    self._market_data_source == MarketDataSource.REAL_READONLY
                    or (
                        self._settings.has_dedicated_data_credentials
                        and (data_key != primary_key or data_secret != primary_secret)
                    )
                )

                if separate_clients:
                    # Dual-Client: isolated Read-Only data stack + separate paper trade stack
                    (
                        self._data_auth,
                        self._data_rate_limiter,
                        self._data_rest_client,
                        self._data_ws_client,
                    ) = self._build_kiwoom_stack(
                        rest_base_url=data_rest_url,
                        ws_url=data_ws_url,
                        app_key=data_key,
                        app_secret=data_secret,
                        read_only=True,
                        http_client=self._http_client,
                        ws_connect_fn=self._ws_connect_fn,
                    )
                    (
                        self._trade_auth,
                        self._trade_rate_limiter,
                        self._trade_rest_client,
                        self._trade_ws_client,
                    ) = self._build_kiwoom_stack(
                        rest_base_url=trade_rest_url,
                        ws_url=trade_ws_url,
                        app_key=primary_key,
                        app_secret=primary_secret,
                        read_only=False,
                        http_client=self._trade_http_client,
                        ws_connect_fn=self._trade_ws_connect_fn,
                    )
                    logger.info(
                        "Dual-Client mode initialized: data=%s (%s, read_only=True) | trade=%s (%s)",
                        self._market_data_source.value,
                        data_rest_url,
                        self._execution_backend.value,
                        trade_rest_url,
                    )
                else:
                    # Legacy single-key paper/live mode: share one Kiwoom WS/REST stack
                    auth, limiter, rest, ws = self._build_kiwoom_stack(
                        rest_base_url=trade_rest_url,
                        ws_url=trade_ws_url,
                        app_key=primary_key,
                        app_secret=primary_secret,
                        read_only=False,
                        http_client=self._http_client,
                        ws_connect_fn=self._ws_connect_fn,
                    )
                    self._data_auth = self._trade_auth = auth
                    self._data_rate_limiter = self._trade_rate_limiter = limiter
                    self._data_rest_client = self._trade_rest_client = rest
                    self._data_ws_client = self._trade_ws_client = ws

                assert self._trade_rest_client is not None
                assert self._trade_ws_client is not None
                self._broker = KiwoomBroker(
                    strategy=self._strategy,
                    rest_client=self._trade_rest_client,
                    position_monitor=self._position_monitor,
                    ws_client=self._trade_ws_client,
                    allow_live_url=(mode == BotMode.LIVE),
                )

            self._broker.on_fill(self._on_fill)
            self._broker.on_position_closed(self._on_position_closed)

            # 4. Screener, WatchlistManager, and MarketDataEngine (always wired to data_* clients)
            self._subscriber = _OrchestratorSubscriber(
                trigger_engine=self._trigger_engine,
                now_fn=self._now_utc,
                ws_client=self._data_ws_client,
            )
            self._condition_screener = ConditionSearchScreener(
                self._strategy.screener,
                ws_client=self._data_ws_client,
            )
            if self._data_rest_client is not None and self._strategy.screener.mode in (
                ScreenerMode.RANKING,
                ScreenerMode.HYBRID,
            ):
                self._ranking_screener = RankingRestScreener(
                    self._strategy.screener,
                    rest_client=self._data_rest_client,
                )
            self._watchlist = WatchlistManager(
                self._strategy.screener,
                subscriber=self._subscriber,
                condition_screener=self._condition_screener,
                ranking_screener=self._ranking_screener,
                held_symbols_provider=lambda: self._position_monitor.held_symbols,
                trade_reentry_provider=self._trigger_engine.get_trade_reentry_count,
            )
            self._regime_tracker = MarketRegimeTracker(
                self._strategy.market_regime,
                rest_client=self._data_rest_client,
            )
            self._supply_cache = ProgramSupplyCache(
                self._strategy.program_supply,
                rest_client=self._data_rest_client,
                market_data_source=self._market_data_source,
            )
            self._market_data = MarketDataEngine(
                self._strategy.market_data,
                metadata_provider=self._watchlist.get_symbol_metadata,
                regime_provider=self._regime_tracker.get_current,
                supply_provider=self._supply_cache.get,
            )

            # Wire WS callbacks & optional raw 0B/0D tick recorder to data_ws_client before connecting
            if mode in (BotMode.PAPER, BotMode.LIVE):
                assert self._data_ws_client is not None
                self._data_ws_client.on_orderbook(self.handle_orderbook)
                self._data_ws_client.on_trade(self.handle_trade)
                if self._record_ticks:
                    self._recorder = TickRecorder(
                        replay_dir=Path("data/replays"),
                        compress_on_close=self._strategy.market_data.compress_recordings,
                        retention_days=self._strategy.market_data.recording_retention_days,
                    )
                    self._data_ws_client.on_raw_market_frame(self._recorder.record_raw_frame)
                    logger.info(
                        "TickRecorder enabled -> %s (compress=%s, retention=%dd)",
                        self._recorder.output_path,
                        self._recorder.compress_on_close,
                        self._recorder.retention_days or 0,
                    )

            # 5. Startup broker reconciliation & external WS login (paper/live)
            if mode in (BotMode.PAPER, BotMode.LIVE) and connect_external:
                summary, existing_positions = await self._broker.reconcile_on_startup()
                self._account_summary = summary
                holdings_val = sum(
                    int(round(p.entry_avg_price * p.quantity)) for p in existing_positions.values()
                )
                self._initial_equity_krw = max(
                    1, summary.orderable_cash_krw + holdings_val
                )
                for sym, pos in existing_positions.items():
                    self._watchlist.mark_held(sym)
                    self._trigger_engine.reset_position_timers(sym)
                    if pos.position_id is None:
                        pos.position_id = await self._repo.open_position(pos)
                    self._last_highest_persisted[sym] = pos.highest_price

                # Restore ONLY today's KST counters, per-symbol exits, and realized PnL (never prior days)
                await self._restore_daily_state_from_db()

                # Login data WS (for 0B/0D/CNSR) and trade WS (if distinct, for 00/04)
                assert self._data_ws_client is not None
                await self._data_ws_client.start()
                await self._data_ws_client.wait_connected(timeout=15.0)
                if self._trade_ws_client is not None:
                    if self._trade_ws_client is not self._data_ws_client:
                        await self._trade_ws_client.start()
                        await self._trade_ws_client.wait_connected(timeout=15.0)
                    await self._trade_ws_client.enable_account_streams()
                await self._watchlist.refresh(now_kst=self._now_kst_time())
                await self._poll_multifactor_context(now=self._now_utc(), force=True)
                self._last_screener_refresh_mono = asyncio.get_running_loop().time()
                self._last_account_sync_mono = self._last_screener_refresh_mono
            elif mode in (BotMode.PAPER, BotMode.LIVE):
                # Restore KST-today state even when connect_external=False (e.g. smoke/bootstrap tests)
                await self._restore_daily_state_from_db()

            # 6. Build FastAPI dashboard app (skipped in fast_eval mode)
            if not self._fast_eval:
                controls = DashboardControls(
                    toggle_pause_buys=self.toggle_pause_buys,
                    panic_close_all=self.panic_close_all,
                    export_daily_csv=self.export_daily_csv,
                )
                report_dir = Path("data/reports")
                self._optimizer_manager = OptimizerJobManager(
                    db_path=self._settings.sqlite_db_path,
                    strategy_config_path=self._settings.strategy_config_path,
                    replay_dir=Path("data/replays"),
                    report_dir=report_dir,
                )
                self._dashboard_app = create_dashboard_app(
                    self._dashboard_state,
                    controls,
                    db_path=self._settings.sqlite_db_path,
                    report_dir=report_dir,
                    optimizer_manager=self._optimizer_manager,
                    basic_auth_username=self._settings.dashboard_username,
                    basic_auth_password=self._settings.dashboard_password.get_secret_value(),
                )
                if self._dashboard_enabled:
                    await self._refresh_dashboard_state(emit=False)
            self._is_started = True
        except BaseException:
            # Close any already-opened DB (aiosqlite worker thread) / clients immediately so exit cannot hang
            await self.shutdown(export_csv=False, collect_report=False)
            raise

    async def _restore_daily_state_from_db(
        self,
        *,
        ref_utc: datetime | None = None,
    ) -> DailySummary:
        """Restore today's KST (`Asia/Seoul`) trade counters, exit history, and realized PnL."""
        assert self._repo is not None
        today_kst = self._now_kst_date(ref_utc)
        today_kst_str = today_kst.strftime("%Y-%m-%d")
        self._active_trade_date = today_kst
        self._trigger_engine.reset_daily(trade_date=today_kst)
        self._risk_manager.reset_daily(trade_date=today_kst)

        daily_summary = await self._repo.get_daily_summary(trade_date=today_kst_str)
        daily_entries = await self._repo.count_daily_entries(trade_date=today_kst_str)
        symbol_exits = await self._repo.get_daily_symbol_exit_stats(trade_date=today_kst_str)

        restored_entries = max(daily_summary.trade_count, daily_entries)
        self._trigger_engine.set_daily_entry_count(
            restored_entries,
            trade_date=today_kst,
            force=True,
        )
        self._trigger_engine.restore_symbol_exit_stats(symbol_exits)
        if isinstance(self._broker, (KiwoomBroker, ReplayPaperBroker)):
            self._broker.set_daily_realized_pnl(daily_summary.total_realized_pnl_krw)
        logger.info(
            "Restored KST daily state for %s: entries=%d, closed_trades=%d, realized_pnl=%.0f KRW",
            today_kst_str,
            restored_entries,
            daily_summary.trade_count,
            daily_summary.total_realized_pnl_krw,
        )
        return daily_summary

    async def _maybe_rollover_daily_state(self, *, now_utc: datetime | None = None) -> bool:
        """Reset daily counters, PnL, and circuit-breaker state when KST calendar date advances."""
        if self._settings.bot_mode not in (BotMode.PAPER, BotMode.LIVE):
            return False
        current_kst_date = self._now_kst_date(now_utc)
        if self._active_trade_date is None:
            self._active_trade_date = current_kst_date
            self._trigger_engine.ensure_trade_date(current_kst_date)
            self._risk_manager.ensure_trade_date(current_kst_date)
            return False
        if current_kst_date == self._active_trade_date:
            return False

        prev_date = self._active_trade_date
        self._active_trade_date = current_kst_date
        self._trigger_engine.reset_daily(trade_date=current_kst_date)
        self._risk_manager.reset_daily(trade_date=current_kst_date)
        if isinstance(self._broker, (KiwoomBroker, ReplayPaperBroker)):
            self._broker.reset_daily_pnl()
        self._eod_close_done = False
        self._block_counts.clear()
        self._last_blocked_persisted_at.clear()
        if self._condition_screener is not None:
            self._condition_screener.reset_daily()
        if self._watchlist is not None:
            self._watchlist.reset_daily()
        self._initial_equity_krw = max(1, self._current_total_equity_krw())
        logger.info(
            "KST daily rollover complete: %s -> %s (counters, reentry, realized PnL, circuit breaker reset)",
            prev_date.isoformat(),
            current_kst_date.isoformat(),
        )
        return True

    async def _start_dashboard_server(self) -> None:
        if not self._enable_dashboard or self._dashboard_app is None:
            return
        config = uvicorn.Config(
            app=self._dashboard_app,
            host=self._settings.dashboard_host,
            port=self._settings.dashboard_port,
            log_level="warning",
            access_log=False,
        )
        self._dashboard_server = uvicorn.Server(config)
        self._dashboard_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._dashboard_task = asyncio.create_task(self._dashboard_server.serve())
        logger.info(
            "Monitoring dashboard started at http://%s:%d",
            self._settings.dashboard_host,
            self._settings.dashboard_port,
        )

    async def _stop_dashboard_server(self) -> None:
        if self._dashboard_server is not None:
            self._dashboard_server.should_exit = True
        if self._dashboard_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._dashboard_task, timeout=3.0)
            self._dashboard_task = None
        self._dashboard_server = None

    @staticmethod
    async def _close_bounded(awaitable: Any, *, timeout: float = 5.0) -> None:
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(awaitable, timeout=timeout)

    @staticmethod
    def _unique_resources(*items: Any) -> list[Any]:
        seen: set[int] = set()
        unique: list[Any] = []
        for item in items:
            if item is not None and id(item) not in seen:
                seen.add(id(item))
                unique.append(item)
        return unique

    async def shutdown(
        self,
        *,
        export_csv: bool = True,
        collect_report: bool = True,
    ) -> RunReport:
        """Idempotently stop loops, WS/REST/broker/recorder, optionally export CSV, and close SQLite."""
        if self._housekeeping_task is not None:
            self._housekeeping_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._housekeeping_task, timeout=3.0)
            self._housekeeping_task = None

        await self._stop_dashboard_server()
        if self._optimizer_manager is not None:
            await self._close_bounded(self._optimizer_manager.shutdown())
            self._optimizer_manager = None

        if self._condition_screener is not None:
            await self._close_bounded(self._condition_screener.stop())
        for ws in self._unique_resources(self._data_ws_client, self._trade_ws_client):
            await self._close_bounded(ws.stop())
        if self._broker is not None:
            await self._close_bounded(self._broker.close())
        for rest in self._unique_resources(self._data_rest_client, self._trade_rest_client):
            await self._close_bounded(rest.close())
        for limiter in self._unique_resources(self._data_rate_limiter, self._trade_rate_limiter):
            await self._close_bounded(limiter.close())
        for auth in self._unique_resources(self._data_auth, self._trade_auth):
            await self._close_bounded(auth.close())
        if self._llm_provider is not None:
            await self._close_bounded(self._llm_provider.close())
        if self._recorder is not None:
            with suppress(Exception):
                self._recorder.close()
            self._recorder = None

        if self._db is None or self._repo is None or self._is_closed:
            return RunReport(
                mode=self._settings.bot_mode.value,
                events_processed=self._events_processed,
                summary=DailySummary(),
                initial_cash_krw=self._initial_equity_krw,
                final_cash_krw=self._current_available_cash_krw(),
            )

        csv_path: Path | None = None
        summary = DailySummary()
        closed_positions: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []

        try:
            should_export_csv = export_csv and not self._fast_eval
            if collect_report or should_export_csv:
                trade_date: date | None = (
                    self._replay_trade_date
                    if self._settings.bot_mode == BotMode.REPLAY
                    else self._now_kst_date()
                )
                if should_export_csv:
                    try:
                        csv_path = await export_daily_journal_csv(
                            self._repo,
                            trade_date=trade_date,
                            output_dir=self._export_dir,
                        )
                    except Exception:
                        logger.exception("Failed to auto-export daily CSV journal during shutdown")

                summary_date = trade_date.strftime("%Y-%m-%d") if trade_date is not None else None
                with suppress(Exception):
                    summary = await self._repo.get_daily_summary(trade_date=summary_date)
                with suppress(Exception):
                    closed_positions = await self._repo.get_daily_journal_rows(trade_date=summary_date)
                with suppress(Exception):
                    decisions = await self._repo.get_recent_decisions(limit=100)
        finally:
            if not self._is_closed:
                await self._close_bounded(self._db.close())
                self._is_closed = True

        final_cash = self._current_available_cash_krw()
        return RunReport(
            mode=self._settings.bot_mode.value,
            events_processed=self._events_processed,
            summary=summary,
            closed_positions=closed_positions,
            decisions=decisions,
            block_counts_by_symbol={sym: dict(cnt) for sym, cnt in self._block_counts.items()},
            csv_export_path=csv_path,
            replay_file_path=(
                self._replay_file_path if self._settings.bot_mode == BotMode.REPLAY else None
            ),
            initial_cash_krw=self._initial_equity_krw,
            final_cash_krw=final_cash,
        )

    async def run(self) -> RunReport:
        """Run the full orchestrator lifecycle in replay, paper, or live mode."""
        had_error = False
        try:
            await self.setup()
            await self._start_dashboard_server()

            if self._settings.bot_mode == BotMode.REPLAY:
                await self._run_replay()
            else:
                self._housekeeping_task = asyncio.create_task(self._housekeeping_loop())
                await self._stop_event.wait()
        except BaseException:
            had_error = True
            raise
        finally:
            ok_for_report = not had_error or self._is_started
            report = await self.shutdown(
                export_csv=(not self._fast_eval and ok_for_report),
                collect_report=ok_for_report,
            )

        return report

    # --- Replay Mode Runner ---

    async def _run_replay(self) -> None:
        if not self._replay_file_path.exists():
            gz_candidate = (
                Path(f"{self._replay_file_path}.gz")
                if self._replay_file_path.suffix == ".jsonl"
                else None
            )
            if gz_candidate is not None and gz_candidate.exists():
                self._replay_file_path = gz_candidate
            elif self._replay_file_path == Path("data/replays/sample_all_scenarios.jsonl"):
                logger.info("Default replay scenario file missing; generating synthetic scenarios...")
                generate_default_replay_files(self._replay_file_path.parent)
            else:
                raise FileNotFoundError(f"Replay file not found: {self._replay_file_path}")

        if self._replay_speed == 0.0 and (self._fast_eval or self._regular_hours_only):
            logger.debug(
                "Streaming offline replay (O(1) RAM): file=%s, regular_hours_only=%s",
                self._replay_file_path,
                self._regular_hours_only,
            )
            await ReplayFeed.stream_jsonl(
                self._replay_file_path,
                on_condition=self.handle_condition,
                on_orderbook=self.handle_orderbook,
                on_trade=self.handle_trade,
                on_regime=self.handle_regime,
                on_supply=self.handle_supply,
                stop_event=self._stop_event,
                regular_hours_only=self._regular_hours_only,
                progress_callback=self._replay_progress_callback,
            )
        else:
            feed = ReplayFeed.from_jsonl(
                self._replay_file_path,
                speed=self._replay_speed,
                regular_hours_only=self._regular_hours_only,
            )
            logger.info(
                "Starting offline replay: file=%s, events=%d, speed=%s",
                self._replay_file_path,
                len(feed.items),
                "max" if self._replay_speed == 0.0 else f"{self._replay_speed}x",
            )
            await feed.stream(
                on_condition=self.handle_condition,
                on_orderbook=self.handle_orderbook,
                on_trade=self.handle_trade,
                on_regime=self.handle_regime,
                on_supply=self.handle_supply,
                stop_event=self._stop_event,
                regular_hours_only=self._regular_hours_only,
            )
        # Final housekeeping pass for any expired resting limit orders / EOD checks
        await self._check_replay_housekeeping()
        if self._should_refresh_dashboard_on_tick:
            await self._refresh_dashboard_state(emit=True)

    # --- Real-time Event Pipeline ---

    async def handle_regime(self, snapshot: MarketRegimeSnapshot) -> None:
        """Ingest a recorded REGIME snapshot during offline replay."""
        if snapshot.updated_at is not None:
            self._current_event_ts = snapshot.updated_at
            if self._settings.bot_mode == BotMode.REPLAY:
                self._replay_trade_date = self._to_kst_date(snapshot.updated_at)
        self._events_processed += 1
        if self._regime_tracker is not None:
            self._regime_tracker.ingest_snapshot(snapshot)

    async def handle_supply(self, snapshot: ProgramSupplySnapshot) -> None:
        """Ingest a recorded SUPPLY snapshot during offline replay."""
        if snapshot.updated_at is not None:
            self._current_event_ts = snapshot.updated_at
            if self._settings.bot_mode == BotMode.REPLAY:
                self._replay_trade_date = self._to_kst_date(snapshot.updated_at)
        self._events_processed += 1
        if self._supply_cache is not None:
            self._supply_cache.ingest_snapshot(snapshot)

    async def handle_condition(self, event: ConditionEvent) -> None:
        """Process 02 condition insert/delete/snapshot event."""
        assert self._condition_screener is not None
        self._current_event_ts = event.timestamp
        if self._settings.bot_mode == BotMode.REPLAY:
            self._replay_trade_date = self._to_kst_date(event.timestamp)
        self._events_processed += 1

        await self._condition_screener.handle_condition_event(event)
        if self._should_refresh_dashboard_on_tick:
            await self._refresh_dashboard_state(emit=True)

    async def handle_orderbook(self, orderbook: OrderbookSnapshot) -> None:
        """Process 0D orderbook snapshot: update MarketDataEngine and paper broker matching."""
        assert self._market_data is not None
        self._current_event_ts = orderbook.timestamp
        if self._settings.bot_mode == BotMode.REPLAY:
            self._replay_trade_date = self._to_kst_date(orderbook.timestamp)
        self._events_processed += 1

        self._market_data.on_orderbook(orderbook)
        if isinstance(self._broker, ReplayPaperBroker):
            await self._broker.update_orderbook(orderbook)

    async def handle_trade(self, tick: TradeTick) -> None:
        """Process 0B trade tick: features -> 0ms PositionMonitor -> Stage-1/2 LLM -> Risk -> Broker."""
        assert self._market_data is not None
        self._current_event_ts = tick.timestamp
        if self._settings.bot_mode == BotMode.REPLAY:
            self._replay_trade_date = self._to_kst_date(tick.timestamp)
        else:
            await self._maybe_rollover_daily_state(now_utc=tick.timestamp)
        self._events_processed += 1

        # Ensure symbol is registered if ticks arrive for a fallback/external symbol
        norm = normalize_symbol(tick.symbol)
        self._trigger_engine.register_symbol(norm, subscribed_at=tick.timestamp)

        snapshot = self._market_data.on_trade(tick)
        if isinstance(self._broker, ReplayPaperBroker):
            await self._broker.update_trade(tick)

        # Step 1: Zero-latency PositionMonitor check (Hard SL / Hard TP / Trailing Stop / EOD)
        # Never emit early SELL while a BUY or SELL order is still in progress for the symbol.
        now_kst = self._now_kst_time()
        pending_buys = self._current_pending_buy_symbols()
        pending_sells = self._current_pending_sell_symbols()
        exit_intent = (
            None
            if (norm in pending_buys or norm in pending_sells)
            else self._position_monitor.on_tick(tick, now_kst=now_kst)
        )

        # Persist updated highest_price when it advances on an open position (skipped in fast_eval)
        open_pos = self._position_monitor.get(norm)
        if (
            not self._fast_eval
            and open_pos is not None
            and open_pos.position_id is not None
            and open_pos.highest_price > self._last_highest_persisted.get(norm, 0.0)
        ):
            self._last_highest_persisted[norm] = open_pos.highest_price
            assert self._repo is not None
            await self._repo.update_position_highest(open_pos.position_id, open_pos.highest_price)

        if exit_intent is not None:
            if not self._fast_eval:
                self._dashboard_state.set_trigger_status(
                    norm,
                    f"EXIT: {exit_intent.close_reason.value if exit_intent.close_reason else 'CLOSE'}",
                )
            try:
                await self._submit_intent(exit_intent, ts=tick.timestamp)
            except Exception:
                if norm not in self._current_pending_sell_symbols():
                    self._position_monitor.revert_closing(norm)
                logger.exception("[%s] 0ms exit submission failed", norm)
            if self._should_refresh_dashboard_on_tick:
                await self._refresh_dashboard_state(emit=True)
            return

        # Step 2: Check resting limit order timeouts in replay mode
        if isinstance(self._broker, ReplayPaperBroker):
            await self._cancel_expired_replay_limit_orders(now=tick.timestamp)

        # Step 3: Stage-1 Local Trigger -> Stage-2 LLM -> RiskManager -> Broker
        await self._evaluate_snapshot_for_llm(snapshot, now=tick.timestamp, now_kst=now_kst)
        if self._should_refresh_dashboard_on_tick:
            await self._refresh_dashboard_state(emit=False)

    async def _maybe_record_blocked_signal(
        self,
        *,
        snapshot: FeatureSnapshot,
        block_key: str,
        block_reason: str,
        now: datetime,
    ) -> None:
        """Persist throttled Stage-1 blocked entry signals for post-market AI analysis."""
        tel = self._strategy.telemetry
        if self._fast_eval or not tel.record_blocked_signals or self._repo is None:
            return
        if tel.skip_after_hours_blocked_signals and not is_regular_market_kst(now):
            return
        sym = normalize_symbol(snapshot.symbol)
        throttle_key = (sym, block_key)
        ttl_sec = max(0.0, float(tel.blocked_signal_sample_interval_sec))
        last_ts = self._last_blocked_persisted_at.get(throttle_key)
        if last_ts is not None and ttl_sec > 0.0 and (now - last_ts).total_seconds() < ttl_sec:
            return

        if len(self._last_blocked_persisted_at) > 512 and ttl_sec > 0.0:
            self._last_blocked_persisted_at = {
                k: ts
                for k, ts in self._last_blocked_persisted_at.items()
                if (now - ts).total_seconds() < ttl_sec
            }

        self._last_blocked_persisted_at[throttle_key] = now
        with suppress(Exception):
            await self._repo.insert_blocked_signal(
                mode=self._settings.bot_mode.value,
                symbol=sym,
                detection_source=snapshot.detection_source or "unknown",
                block_key=block_key,
                block_reason=block_reason,
                last_price=snapshot.price_context.last_price,
                vwap_gap_pct=round(snapshot.price_context.vwap_deviation_pct, 3),
                buy_ratio_10s=round(snapshot.trade_flow.buy_vol_ratio_10s, 3),
                exec_strength_10s=round(snapshot.trade_flow.exec_strength_10s, 2),
                context_payload=serialize_multifactor_context(snapshot),
                created_at=now,
            )

    async def _evaluate_snapshot_for_llm(
        self,
        snapshot: FeatureSnapshot,
        *,
        now: datetime,
        now_kst: time,
    ) -> None:
        assert self._agent is not None
        assert self._repo is not None
        if self._settings.bot_mode in (BotMode.PAPER, BotMode.LIVE):
            await self._maybe_rollover_daily_state(now_utc=now)
        sym = normalize_symbol(snapshot.symbol)

        if sym in self._in_flight_llm_symbols:
            return

        has_pending_buy = sym in self._current_pending_buy_symbols()
        if has_pending_buy:
            self._dashboard_state.set_trigger_status(sym, "BLOCK: pending_buy_order_in_progress")
            return

        has_pending_sell = sym in self._current_pending_sell_symbols()
        if has_pending_sell:
            self._dashboard_state.set_trigger_status(sym, "BLOCK: pending_sell_order_in_progress")
            return

        pos = self._position_monitor.get(sym)
        if pos is not None and pos.state != PositionState.OPEN:
            # Position is currently CLOSING; do not trigger duplicate LLM decisions
            self._dashboard_state.set_trigger_status(
                sym, f"BLOCK: position_not_open(state={pos.state.value})"
            )
            return

        # If manual pause is active, skip new entry evaluation for flat symbols (keep held exits running!)
        if pos is None and self._new_buys_paused:
            self._dashboard_state.set_trigger_status(sym, "PAUSED: 신규 매수 일시정지")
            return

        available_cash = self._current_available_cash_krw()
        self._in_flight_llm_symbols.add(sym)
        try:
            eval_res = await self._agent.evaluate(
                snapshot,
                position=pos,
                has_pending_buy=has_pending_buy,
                has_pending_sell=has_pending_sell,
                available_cash_krw=available_cash,
                now=now,
                now_kst=now_kst,
                daily_trade_count=self._trigger_engine.daily_entry_count,
            )
        finally:
            self._in_flight_llm_symbols.discard(sym)

        if not eval_res.trigger.triggered or eval_res.trigger.event is None or eval_res.llm_result is None:
            block_reason = eval_res.trigger.block_reason or "IDLE"
            if eval_res.trigger.block_reason:
                key = block_reason.split("(", 1)[0]
                self._block_counts.setdefault(sym, Counter())[key] += 1
                self._dashboard_state.set_trigger_status(sym, f"BLOCK: {block_reason}")
                if pos is None:
                    await self._maybe_record_blocked_signal(
                        snapshot=snapshot,
                        block_key=key,
                        block_reason=block_reason,
                        now=now,
                    )
            return

        trig_event = eval_res.trigger.event
        llm_result = eval_res.llm_result
        decision = llm_result.decision
        self._dashboard_state.set_trigger_status(
            sym,
            f"FIRED: {trig_event.trigger_type.value} -> {decision.action.value}",
        )

        # Re-check pause & latest position / pending order state after async LLM call
        latest_positions = self._position_monitor.positions
        latest_pending_buys = self._current_pending_buy_symbols()
        latest_pending_sells = self._current_pending_sell_symbols()
        if self._new_buys_paused and decision.action == ActionType.BUY:
            risk_approved = False
            risk_reject_reason: str | None = "new_buys_paused"
            approved_intent: OrderIntent | None = None
        else:
            total_equity = self._current_total_equity_krw()
            realized_pnl = self._current_daily_realized_pnl_krw()
            unrealized_pnl = self._current_daily_unrealized_pnl_krw()
            risk_check = self._risk_manager.evaluate_decision(
                decision=decision,
                snapshot=trig_event.snapshot,
                available_cash_krw=self._current_available_cash_krw(),
                total_equity_krw=total_equity,
                daily_realized_pnl_krw=realized_pnl,
                daily_unrealized_pnl_krw=unrealized_pnl,
                daily_trade_count=self._trigger_engine.daily_entry_count,
                open_positions=latest_positions,
                pending_buy_symbols=latest_pending_buys,
                pending_sell_symbols=latest_pending_sells,
                trigger_type=trig_event.trigger_type,
                now=now,
                now_kst=now_kst,
            )
            risk_approved = risk_check.approved
            risk_reject_reason = risk_check.reject_reason
            approved_intent = risk_check.intent

        # Persist LLM decision in SQLite (with multi-factor context_json for PR #7 telemetry)
        decision_id = await self._repo.insert_decision(
            mode=self._settings.bot_mode.value,
            symbol=sym,
            detection_source=snapshot.detection_source or "unknown",
            detected_elapsed_sec=snapshot.detected_elapsed_sec,
            trigger_type=trig_event.trigger_type.value,
            input_snapshot=eval_res.context_payload or {},
            llm_result=llm_result,
            risk_approved=risk_approved,
            risk_reject_reason=risk_reject_reason,
            context_payload=eval_res.multifactor_context,
            created_at=now,
        )

        if not self._fast_eval:
            self._dashboard_state.record_decision(
                {
                    "id": decision_id,
                    "timestamp": now.isoformat(),
                    "symbol": sym,
                    "detection_source": snapshot.detection_source or "unknown",
                    "trigger_type": trig_event.trigger_type.value,
                    "action": decision.action.value,
                    "confidence": decision.confidence,
                    "order_type": decision.order_type.value,
                    "latency_ms": llm_result.latency_ms,
                    "provider": llm_result.provider,
                    "model": llm_result.model,
                    "is_fallback": llm_result.is_fallback,
                    "risk_approved": risk_approved,
                    "risk_reject_reason": risk_reject_reason,
                    "reason": decision.reason,
                },
                emit=self._should_refresh_dashboard_on_tick,
            )

        if not risk_approved or approved_intent is None:
            return

        # Execute approved BUY or SELL
        if approved_intent.side == OrderSide.SELL:
            if (
                sym in self._current_pending_sell_symbols()
                or sym in self._current_pending_buy_symbols()
            ):
                return
            locked_intent = self._position_monitor.request_close(
                sym,
                expected_price=approved_intent.expected_price,
                close_reason=CloseReason.LLM_SELL,
                order_type=approved_intent.order_type,
                limit_price=approved_intent.limit_price,
                decision_id=decision_id,
                reason=decision.reason,
            )
            if locked_intent is None:
                return
            try:
                await self._submit_intent(locked_intent, ts=now)
            except Exception:
                if sym not in self._current_pending_sell_symbols():
                    self._position_monitor.revert_closing(sym)
                logger.exception("[%s] LLM_SELL submission failed", sym)
        else:
            buy_intent = approved_intent.model_copy(update={"decision_id": decision_id})
            try:
                await self._submit_intent(buy_intent, ts=now)
            except Exception:
                logger.exception("[%s] BUY order submission failed", sym)

        if self._should_refresh_dashboard_on_tick:
            await self._refresh_dashboard_state(emit=True)

    async def _submit_intent(self, intent: OrderIntent, *, ts: datetime) -> OrderRecord:
        assert self._broker is not None
        assert self._repo is not None
        if isinstance(self._broker, ReplayPaperBroker):
            record = await self._broker.submit_order(intent, now=ts)
        else:
            record = await self._broker.submit_order(intent)
        # Ensure resting/submitted orders are persisted even before fills arrive
        if record.status != OrderStatus.FILLED:
            await self._repo.upsert_order(record)
        return record

    # --- Broker Event Callbacks ---

    async def _on_fill(self, order: OrderRecord, fill: FillEvent) -> None:
        assert self._repo is not None
        assert self._watchlist is not None

        await self._repo.record_fill_and_update_order(order, fill)
        sym = normalize_symbol(order.symbol)

        if order.side == OrderSide.BUY:
            pos = self._position_monitor.get(sym)
            if pos is not None:
                was_new_position = pos.position_id is None
                if was_new_position:
                    pos.position_id = await self._repo.open_position(pos)
                    self._trigger_engine.record_position_opened(sym, opened_at=fill.timestamp)
                else:
                    await self._repo.update_position_fill(pos)
                    self._trigger_engine.reset_position_timers(sym)
                self._last_highest_persisted[sym] = pos.highest_price
            self._watchlist.mark_held(sym)

        if self._should_refresh_dashboard_on_tick:
            await self._refresh_dashboard_state(emit=True)

    async def _on_position_closed(self, pos: Position) -> None:
        assert self._repo is not None
        assert self._watchlist is not None

        await self._repo.close_position(pos)
        sym = normalize_symbol(pos.symbol)
        self._watchlist.unmark_held(sym)
        self._trigger_engine.record_position_closed(
            sym,
            closed_at=pos.closed_at or self._now_utc(),
        )
        self._last_highest_persisted.pop(sym, None)
        if self._should_refresh_dashboard_on_tick:
            await self._refresh_dashboard_state(emit=True)

    # --- Background 1-second Housekeeping Loop ---

    async def _housekeeping_loop(self) -> None:
        """1-second loop for LIMIT timeouts, 20s periodic reviews, 15:18 EOD close, and screener refresh."""
        while not self._stop_event.is_set():
            try:
                await self.run_housekeeping_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Housekeeping tick failed")

            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self._housekeeping_interval,
                )

    async def run_housekeeping_tick(
        self,
        *,
        now_utc: datetime | None = None,
        now_kst: time | None = None,
    ) -> None:
        """Execute a single 1-second housekeeping cycle (callable directly in unit/integration tests)."""
        ref_utc = now_utc or self._now_utc()
        await self._maybe_rollover_daily_state(now_utc=ref_utc)
        ref_kst = now_kst or self._now_kst_time(ref_utc)

        # 1. Unfilled LIMIT timeout check (backup sweep for paper/live & replay)
        await self._cancel_expired_limit_orders(now=ref_utc)

        # 2. KST 15:18 EOD forced market liquidation of all OPEN positions
        pending_buys = self._current_pending_buy_symbols()
        pending_sells = self._current_pending_sell_symbols()
        if not self._eod_close_done and self._risk_manager.is_eod_force_close_time(ref_kst):
            latest_prices = {
                sym: self._latest_price_for(sym)
                for sym in self._position_monitor.positions
            }
            eod_intents = self._position_monitor.check_eod_force_close(
                now_kst=ref_kst,
                latest_prices=latest_prices,
            )
            if eod_intents:
                logger.warning(
                    "KST %s reached: executing EOD_CLOSE market liquidation for %d positions",
                    ref_kst.strftime("%H:%M"),
                    len(eod_intents),
                )
            for intent in eod_intents:
                if intent.symbol in pending_sells or intent.symbol in pending_buys:
                    if intent.symbol in pending_buys:
                        self._position_monitor.revert_closing(intent.symbol)
                    continue
                try:
                    await self._submit_intent(intent, ts=ref_utc)
                except Exception:
                    if intent.symbol not in self._current_pending_sell_symbols():
                        self._position_monitor.revert_closing(intent.symbol)
                    logger.exception("[%s] EOD_CLOSE submission failed", intent.symbol)
            self._eod_close_done = True

        # 3. Periodic 20s LLM re-evaluation for open positions (even during quiet tape)
        assert self._market_data is not None
        pending_buys = self._current_pending_buy_symbols()
        pending_sells = self._current_pending_sell_symbols()
        for sym, pos in list(self._position_monitor.positions.items()):
            if pos.state != PositionState.OPEN or sym in pending_sells or sym in pending_buys:
                continue
            snap = self._market_data.get_snapshot(sym, now=ref_utc)
            if snap is not None:
                await self._evaluate_snapshot_for_llm(snap, now=ref_utc, now_kst=ref_kst)

        # 4. Periodic screener / condition window sync & account summary refresh (paper/live)
        if self._settings.bot_mode in (BotMode.PAPER, BotMode.LIVE) and self._watchlist is not None:
            loop_now = asyncio.get_running_loop().time()
            if (
                loop_now - self._last_screener_refresh_mono
                >= self._strategy.screener.refresh_interval_seconds
            ):
                await self._watchlist.refresh(now_kst=ref_kst)
                self._last_screener_refresh_mono = loop_now

            if self._broker is not None and loop_now - self._last_account_sync_mono >= 30.0:
                with suppress(Exception):
                    self._account_summary = await self._broker.get_account_summary()
                self._last_account_sync_mono = loop_now

            await self._poll_multifactor_context(now=ref_utc, force=False)
            if self._recorder is not None:
                with suppress(Exception):
                    self._recorder.maybe_rollover(now=ref_utc)

        if self._should_refresh_dashboard_on_tick:
            await self._refresh_dashboard_state(emit=True)

    async def _poll_multifactor_context(self, *, now: datetime, force: bool = False) -> None:
        """Asynchronously refresh market regime (12s) and watchlist program supply (25s) caches."""
        if self._regime_tracker is not None and (force or self._regime_tracker.should_poll(now)):
            with suppress(Exception):
                regime_snap = await self._regime_tracker.poll_once(now=now)
                if self._recorder is not None:
                    self._recorder.record_regime(regime_snap)

        if (
            self._supply_cache is not None
            and self._watchlist is not None
            and (force or self._supply_cache.should_poll(now))
        ):
            active_syms = self._watchlist.active_watchlist
            self._supply_cache.prune_symbols(active_syms)
            if active_syms:
                with suppress(Exception):
                    supply_snaps = await self._supply_cache.poll_symbols(active_syms, now=now)
                    if self._recorder is not None:
                        for supply_snap in supply_snaps.values():
                            self._recorder.record_supply(supply_snap)

    async def _check_replay_housekeeping(self) -> None:
        if self._current_event_ts is not None:
            await self._cancel_expired_replay_limit_orders(now=self._current_event_ts)

    async def _cancel_expired_replay_limit_orders(self, *, now: datetime) -> None:
        if not isinstance(self._broker, ReplayPaperBroker):
            return
        timeout_sec = float(self._strategy.risk.unfilled_order_timeout_seconds)
        for order_id, record in list(self._broker._resting_limit_orders.items()):
            elapsed = (now - record.created_at).total_seconds()
            if elapsed >= timeout_sec:
                cancelled = await self._broker.cancel_order(order_id)
                if self._repo is not None:
                    await self._repo.upsert_order(cancelled)

    async def _cancel_expired_limit_orders(self, *, now: datetime) -> None:
        if isinstance(self._broker, ReplayPaperBroker):
            await self._cancel_expired_replay_limit_orders(now=now)
            return
        if isinstance(self._broker, KiwoomBroker):
            timeout_sec = float(self._strategy.risk.unfilled_order_timeout_seconds)
            active_statuses = {OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}
            for order_id, record in list(self._broker._orders.items()):
                if record.order_type != OrderType.LIMIT or record.status not in active_statuses:
                    continue
                if (now - record.created_at).total_seconds() >= timeout_sec:
                    with suppress(Exception):
                        cancelled = await self._broker.cancel_order(order_id)
                        if self._repo is not None:
                            await self._repo.upsert_order(cancelled)

    # --- Account & Dashboard State Helpers ---

    def _latest_price_for(self, symbol: str) -> int:
        norm = normalize_symbol(symbol)
        if self._market_data is not None:
            buf = self._market_data.get_buffer(norm)
            if buf is not None and buf.last_price > 0:
                return buf.last_price
        return 0

    def _current_available_cash_krw(self) -> int:
        if isinstance(self._broker, ReplayPaperBroker):
            return self._broker.cash_krw
        if isinstance(self._broker, KiwoomBroker):
            return self._broker.last_account_summary.orderable_cash_krw
        return self._account_summary.orderable_cash_krw

    def _current_daily_realized_pnl_krw(self) -> float:
        if isinstance(self._broker, (ReplayPaperBroker, KiwoomBroker)):
            return self._broker.daily_realized_pnl_krw
        return 0.0

    def _current_daily_unrealized_pnl_krw(self) -> float:
        total = 0.0
        for sym, pos in self._position_monitor.positions.items():
            px = self._latest_price_for(sym) or int(round(pos.entry_avg_price))
            total += pos.unrealized_pnl_krw(float(px))
        return round(total, 2)

    def _current_total_equity_krw(self) -> int:
        if isinstance(self._broker, ReplayPaperBroker):
            return self._broker.total_equity_krw
        holdings_val = 0.0
        for sym, pos in self._position_monitor.positions.items():
            px = self._latest_price_for(sym) or int(round(pos.entry_avg_price))
            holdings_val += px * pos.quantity
        return max(self._initial_equity_krw, int(round(self._current_available_cash_krw() + holdings_val)))

    def _current_pending_buy_symbols(self) -> set[str]:
        if isinstance(self._broker, (ReplayPaperBroker, KiwoomBroker)):
            return self._broker.pending_buy_symbols
        return set()

    def _current_pending_sell_symbols(self) -> set[str]:
        if isinstance(self._broker, (ReplayPaperBroker, KiwoomBroker)):
            return self._broker.pending_sell_symbols
        return set()

    @staticmethod
    def _format_candle_1m_summary(candles: CandleFeatures) -> str:
        if candles.bars_1m_count <= 0 or (
            candles.last_1m_body_pct is None and candles.last_1m_upper_wick_ratio is None
        ):
            return "웜업 중"
        parts: list[str] = []
        if candles.last_1m_body_pct is not None:
            parts.append(f"몸통 {candles.last_1m_body_pct:+.2f}%")
        if candles.last_1m_upper_wick_ratio is not None:
            parts.append(f"윗꼬리 {candles.last_1m_upper_wick_ratio * 100:.0f}%")
        return " · ".join(parts)

    async def _refresh_dashboard_state(self, *, emit: bool = True) -> None:
        if self._watchlist is None or self._market_data is None:
            return

        now_ts = self._now_utc()
        cash = self._current_available_cash_krw()
        equity = self._current_total_equity_krw()
        realized = self._current_daily_realized_pnl_krw()
        unrealized = self._current_daily_unrealized_pnl_krw()
        cb_tripped, pnl_pct = self._risk_manager.is_circuit_breaker_tripped(
            daily_realized_pnl_krw=realized,
            daily_unrealized_pnl_krw=unrealized,
            total_equity_krw=max(1, self._initial_equity_krw),
        )

        active_conditions_set: set[str] = set()
        if self._data_ws_client is not None:
            active_conditions_set.update(self._data_ws_client.active_condition_names)
        if self._condition_screener is not None:
            active_conditions_set.update(self._condition_screener.registered_conditions)
        if active_conditions_set:
            active_conditions = sorted(active_conditions_set)
        elif self._settings.bot_mode == BotMode.REPLAY:
            active_conditions = [rule.name for rule in self._strategy.screener.conditions]
        else:
            active_conditions = []

        held_set = self._position_monitor.held_symbols
        watchlist_rows: list[dict[str, Any]] = []
        for sym in self._watchlist.active_watchlist:
            snap = self._market_data.get_snapshot(sym, now=now_ts)
            meta = self._watchlist.get_symbol_metadata(sym)
            if snap is not None:
                c = snap.candles
                sup = snap.program_supply
                sup_available = (
                    sup is not None and sup.status == SupplyStatus.AVAILABLE and not sup.is_stale
                )
                watchlist_rows.append(
                    {
                        "symbol": sym,
                        "detection_source": snap.detection_source
                        or (meta.detection_source if meta else ""),
                        "detected_elapsed_sec": snap.detected_elapsed_sec,
                        "reentry_count": snap.reentry_count,
                        "last_price": snap.price_context.last_price,
                        "change_pct": snap.price_context.change_pct,
                        "vwap_deviation_pct": snap.price_context.vwap_deviation_pct,
                        "bid_ask_ratio_5": snap.orderbook.bid_ask_ratio_5,
                        "spread_ticks": snap.orderbook.spread_ticks,
                        "buy_vol_ratio_10s": snap.trade_flow.buy_vol_ratio_10s,
                        "exec_strength_10s": snap.trade_flow.exec_strength_10s,
                        "tick_acceleration": snap.trade_flow.tick_acceleration,
                        "ticks_per_sec_10s": snap.trade_flow.ticks_per_sec_10s,
                        "is_3m_uptrend": c.is_3m_uptrend,
                        "trend_3m_label": c.trend_3m_label,
                        "dist_from_3m_high_pct": c.dist_from_3m_high_pct,
                        "last_1m_upper_wick_ratio": c.last_1m_upper_wick_ratio,
                        "last_1m_body_pct": c.last_1m_body_pct,
                        "candle_1m_summary": self._format_candle_1m_summary(c),
                        "program_supply_status": (
                            SupplyStatus.AVAILABLE.value if sup_available else SupplyStatus.UNKNOWN.value
                        ),
                        "program_net_buy_krw": sup.program_net_buy_krw if sup_available and sup else None,
                        "non_arb_net_buy_krw": sup.non_arb_net_buy_krw if sup_available and sup else None,
                        "program_delta_5m_krw": sup.program_delta_5m_krw if sup_available and sup else None,
                        "last_trigger_status": self._dashboard_state.get_trigger_status(sym),
                        "is_held": sym in held_set,
                    }
                )
            else:
                sup = self._supply_cache.get(sym, now=now_ts) if self._supply_cache is not None else None
                sup_available = (
                    sup is not None and sup.status == SupplyStatus.AVAILABLE and not sup.is_stale
                )
                watchlist_rows.append(
                    {
                        "symbol": sym,
                        "detection_source": meta.detection_source if meta else "",
                        "detected_elapsed_sec": 0.0,
                        "reentry_count": meta.reentry_count if meta else 0,
                        "last_price": 0,
                        "change_pct": 0.0,
                        "vwap_deviation_pct": 0.0,
                        "bid_ask_ratio_5": 0.0,
                        "spread_ticks": 0,
                        "buy_vol_ratio_10s": 0.0,
                        "exec_strength_10s": 0.0,
                        "tick_acceleration": 0.0,
                        "ticks_per_sec_10s": 0.0,
                        "is_3m_uptrend": None,
                        "trend_3m_label": "NEUTRAL",
                        "dist_from_3m_high_pct": None,
                        "last_1m_upper_wick_ratio": None,
                        "last_1m_body_pct": None,
                        "candle_1m_summary": "웜업 중",
                        "program_supply_status": (
                            SupplyStatus.AVAILABLE.value if sup_available else SupplyStatus.UNKNOWN.value
                        ),
                        "program_net_buy_krw": sup.program_net_buy_krw if sup_available and sup else None,
                        "non_arb_net_buy_krw": sup.non_arb_net_buy_krw if sup_available and sup else None,
                        "program_delta_5m_krw": sup.program_delta_5m_krw if sup_available and sup else None,
                        "last_trigger_status": self._dashboard_state.get_trigger_status(sym),
                        "is_held": sym in held_set,
                    }
                )

        position_cards: list[dict[str, Any]] = []
        for sym, pos in sorted(self._position_monitor.positions.items()):
            cur_px = float(self._latest_price_for(sym) or pos.entry_avg_price)
            position_cards.append(
                {
                    "symbol": sym,
                    "detection_source": pos.detection_source,
                    "quantity": pos.quantity,
                    "entry_avg_price": pos.entry_avg_price,
                    "current_price": cur_px,
                    "unrealized_pnl_krw": round(pos.unrealized_pnl_krw(cur_px), 2),
                    "unrealized_pnl_pct": round(pos.unrealized_pnl_pct(cur_px), 3),
                    "highest_price": pos.highest_price,
                    "trailing_activated": pos.trailing_activated,
                    "trailing_stop_pct": pos.trailing_stop_pct,
                    "trailing_activation_pct": pos.trailing_activation_pct,
                    "take_profit_pct": pos.take_profit_pct,
                    "stop_loss_pct": pos.stop_loss_pct,
                    "state": pos.state.value,
                    "opened_at": pos.opened_at.isoformat(),
                }
            )

        summary_patch: dict[str, Any] | None = None
        if self._repo is not None and not self._is_closed:
            summary_date = self._effective_summary_trade_date(now_ts)
            daily = await self._repo.get_daily_summary(trade_date=summary_date)
            summary_patch = {
                "trade_count": daily.trade_count,
                "win_count": daily.win_count,
                "loss_count": daily.loss_count,
                "win_rate_pct": daily.win_rate_pct,
                "avg_slippage_bps": daily.avg_slippage_bps,
                "avg_llm_latency_ms": daily.avg_llm_latency_ms,
            }

        regime_snap = (
            self._regime_tracker.get_current(now_ts)
            if self._regime_tracker is not None
            else None
        )
        ws_data_connected = bool(self._data_ws_client.is_connected) if self._data_ws_client is not None else False
        dual_client_active = bool(
            self._trade_ws_client is not None
            and self._data_ws_client is not None
            and self._trade_ws_client is not self._data_ws_client
        )
        if self._trade_ws_client is None:
            ws_trade_connected = False
        else:
            ws_trade_connected = bool(self._trade_ws_client.is_connected)

        if self._data_ws_client is None:
            ws_connected = False
        elif not dual_client_active:
            ws_connected = ws_data_connected
        else:
            ws_connected = bool(ws_data_connected and ws_trade_connected)

        self._dashboard_state.update_runtime(
            status_patch={
                "market_data_source": self._dashboard_data_source,
                "execution_backend": self._dashboard_execution_backend,
                "ws_connected": ws_connected,
                "ws_data_connected": ws_data_connected,
                "ws_trade_connected": ws_trade_connected,
                "dual_client_active": dual_client_active,
                "active_conditions": active_conditions,
                "using_fallback": bool(self._watchlist.using_fallback and not active_conditions),
                "new_buys_paused": self._new_buys_paused,
                "available_cash_krw": cash,
                "total_equity_krw": equity,
                "daily_realized_pnl_krw": realized,
                "daily_unrealized_pnl_krw": unrealized,
                "daily_pnl_pct": pnl_pct,
                "circuit_breaker_tripped": cb_tripped,
                "market_regime": regime_snap.regime.value if regime_snap is not None else "NEUTRAL",
                "market_regime_5m_pct": (
                    regime_snap.regime_5m_change_pct if regime_snap is not None else None
                ),
                "market_regime_day_pct": (
                    regime_snap.regime_day_change_pct if regime_snap is not None else None
                ),
                "market_regime_source": regime_snap.source if regime_snap is not None else "unknown",
                "market_regime_index_value": regime_snap.index_value if regime_snap is not None else 0.0,
                "market_regime_is_stale": bool(regime_snap.is_stale) if regime_snap is not None else False,
            },
            watchlist=watchlist_rows,
            positions=position_cards,
            summary=summary_patch,
            emit=emit,
        )


def _parse_speed(raw: str) -> float:
    cleaned = raw.strip().lower()
    if cleaned in ("max", "0", "0.0", "inf"):
        return 0.0
    val = float(cleaned)
    if val < 0:
        raise argparse.ArgumentTypeError("--speed must be >= 0 or 'max'")
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `python -m tape_pilot.main` / `tape-pilot`."""
    parser = argparse.ArgumentParser(
        prog="tape-pilot",
        description="KRX intraday scalping bot (Kiwoom REST/WS + low-latency LLM + SSE dashboard)",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in BotMode],
        default=None,
        help="Execution mode: replay | paper | live (overrides BOT_MODE)",
    )
    parser.add_argument(
        "--data-source",
        choices=[s.value for s in MarketDataSource],
        default=None,
        help="Override kiwoom.market_data_source (paper | real_readonly)",
    )
    parser.add_argument(
        "--execution-backend",
        choices=[b.value for b in ExecutionBackend],
        default=None,
        help="Override execution.backend (kiwoom_paper | virtual)",
    )
    parser.add_argument(
        "--replay-file",
        type=Path,
        default=None,
        help="Path to JSONL replay tape (default: data/replays/sample_all_scenarios.jsonl)",
    )
    parser.add_argument(
        "--speed",
        type=_parse_speed,
        default=None,
        help="Replay speed multiplier (e.g., 1.0, 10.0, or max)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record raw 0B/0D packets to data/replays/ in paper/live mode",
    )
    parser.add_argument(
        "--dashboard",
        dest="dashboard",
        action="store_true",
        default=None,
        help="Enable FastAPI real-time monitoring dashboard",
    )
    parser.add_argument(
        "--no-dashboard",
        dest="dashboard",
        action="store_false",
        help="Disable FastAPI real-time monitoring dashboard",
    )
    parser.add_argument(
        "--llm-provider",
        choices=[p.value for p in LLMProviderType],
        default=None,
        help="Override LLM_PROVIDER (gemini | openai_compat | mock)",
    )
    parser.add_argument(
        "--strategy-config",
        type=Path,
        default=None,
        help="Override path to strategy.yaml",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Override SQLite DB path",
    )
    return parser


async def _run_cli_async(args: argparse.Namespace) -> int:
    overrides: dict[str, Any] = {}
    if args.mode is not None:
        overrides["bot_mode"] = BotMode(args.mode)
    if args.replay_file is not None:
        overrides["replay_file_path"] = args.replay_file
    if args.speed is not None:
        overrides["replay_speed"] = args.speed
    if args.dashboard is not None:
        overrides["dashboard_enabled"] = args.dashboard
    if args.llm_provider is not None:
        overrides["llm_provider"] = LLMProviderType(args.llm_provider)
    if args.strategy_config is not None:
        overrides["strategy_config_path"] = args.strategy_config
    if args.db_path is not None:
        overrides["sqlite_db_path"] = args.db_path
    if getattr(args, "data_source", None) is not None:
        overrides["kiwoom_data_env"] = (
            "real" if args.data_source == MarketDataSource.REAL_READONLY.value else "paper"
        )

    settings = AppSettings(**overrides)

    # Isolate ephemeral CLI replay runs in their own clean DB unless --db-path was explicitly given
    if settings.bot_mode == BotMode.REPLAY and args.db_path is None:
        replay_db = Path("data/tape_pilot_replay.db")
        for suffix in ("", "-wal", "-shm"):
            stale = Path(f"{replay_db}{suffix}")
            if stale.exists():
                stale.unlink()
        settings = settings.model_copy(update={"sqlite_db_path": replay_db})

    configure_logging(
        level=settings.log_level,
        log_format=settings.log_format,
        log_file_path=settings.log_file_path,
    )
    strategy = load_strategy_config(settings.strategy_config_path)
    if getattr(args, "data_source", None) is not None:
        strategy = strategy.model_copy(
            update={
                "kiwoom": strategy.kiwoom.model_copy(
                    update={"market_data_source": MarketDataSource(args.data_source)}
                )
            }
        )
    if getattr(args, "execution_backend", None) is not None:
        strategy = strategy.model_copy(
            update={
                "execution": strategy.execution.model_copy(
                    update={"backend": ExecutionBackend(args.execution_backend)}
                )
            }
        )

    orchestrator = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        record_ticks=args.record,
        enable_dashboard=settings.dashboard_enabled,
        replay_file_path=settings.replay_file_path,
        replay_speed=settings.replay_speed,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, orchestrator.request_stop)

    report = await orchestrator.run()
    if settings.bot_mode == BotMode.REPLAY:
        print("\n" + format_replay_report(report))
    return 0


def _lingering_non_daemon_threads() -> list[threading.Thread]:
    main_thread = threading.main_thread()
    return [
        t
        for t in threading.enumerate()
        if t is not main_thread and not t.daemon and t.is_alive()
    ]


def cli(argv: Sequence[str] | None = None) -> int:
    """Synchronous entrypoint for `tape-pilot` script and `python -m tape_pilot.main`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_cli_async(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


def _finalize_process_exit(exit_code: int) -> None:
    """Exit process cleanly; if exiting abnormally and non-daemon threads still linger, force exit."""
    with suppress(Exception):
        sys.stdout.flush()
        sys.stderr.flush()

    if exit_code != 0:
        stray = _lingering_non_daemon_threads()
        for t in stray:
            t.join(timeout=0.2)
        still_alive = _lingering_non_daemon_threads()
        if still_alive:
            names = ", ".join(t.name for t in still_alive)
            print(
                f"[WARN] Forcing exit ({exit_code}) with lingering non-daemon threads: {names}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(exit_code)

    raise SystemExit(exit_code)


if __name__ == "__main__":
    _finalize_process_exit(cli())
