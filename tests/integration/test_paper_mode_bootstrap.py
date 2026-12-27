"""Smoke tests assembling and bootstrapping BOT_MODE=paper dependencies without real network I/O."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from tape_pilot.config import (
    AppSettings,
    BotMode,
    LLMProviderType,
    ScreenerMode,
    load_strategy_config,
)
from tape_pilot.execution.kiwoom_broker import KiwoomBroker
from tape_pilot.kiwoom.rate_limiter import PriorityTokenBucketLimiter
from tape_pilot.kiwoom.rest_client import KiwoomRESTClient
from tape_pilot.kiwoom.ws_client import KiwoomWSClient
from tape_pilot.llm_agent.agent import LLMDecisionAgent
from tape_pilot.llm_agent.client import GeminiProvider, OpenAICompatibleProvider
from tape_pilot.main import TradingOrchestrator, _lingering_non_daemon_threads
from tape_pilot.market_data.features import MarketDataEngine
from tape_pilot.market_data.recorder import TickRecorder
from tape_pilot.risk.manager import RiskManager
from tape_pilot.risk.position_monitor import PositionMonitor
from tape_pilot.screener.condition import ConditionSearchScreener
from tape_pilot.screener.ranking import RankingRestScreener
from tape_pilot.screener.watchlist import WatchlistManager

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakePaperWS:
    """In-memory mock Kiwoom WebSocket handling LOGIN, CNSRLST, CNSRREQ, and REG frames."""

    def __init__(self) -> None:
        self.sent_frames: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.closed = False

    async def send(self, payload: str) -> None:
        frame = json.loads(payload)
        self.sent_frames.append(frame)
        trnm = str(frame.get("trnm", "")).upper()
        if trnm == "LOGIN":
            await self._incoming.put(json.dumps({"trnm": "LOGIN", "return_code": 0, "return_msg": "OK"}))
        elif trnm == "CNSRLST":
            await self._incoming.put(
                json.dumps(
                    {
                        "trnm": "CNSRLST",
                        "return_code": 0,
                        "data": [
                            ["0", "TAPE_EARLY_BREAK"],
                            ["1", "TAPE_GAP_NEW_HIGH"],
                            ["2", "TAPE_PULLBACK_REBREAK"],
                        ],
                    }
                )
            )
        elif trnm == "CNSRREQ":
            await self._incoming.put(
                json.dumps(
                    {
                        "trnm": "CNSRREQ",
                        "return_code": 0,
                        "seq": frame.get("seq", "0"),
                        "data": [{"jmcode": "A000660"}],
                    }
                )
            )

    async def recv(self) -> str:
        msg = await self._incoming.get()
        if msg is None:
            raise RuntimeError("fake ws closed")
        return msg

    def __aiter__(self) -> _FakePaperWS:
        return self

    async def __anext__(self) -> str:
        msg = await self._incoming.get()
        if msg is None:
            raise StopAsyncIteration
        return msg

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self._incoming.put(None)


@pytest.mark.asyncio
async def test_paper_mode_assembles_all_components_condition_and_hybrid_without_network(
    tmp_path: Path,
) -> None:
    """BOT_MODE=paper assembles Limiter, REST, WS, Broker, Screener, PositionMonitor, LLM, and Recorder."""
    # 1. Default condition mode + GeminiProvider + TickRecorder
    settings_cond = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "paper_cond.db",
        kiwoom_app_key="dummy-app-key",
        kiwoom_app_secret="dummy-app-secret",
        kiwoom_account_no="81234567-01",
        kiwoom_rest_rate_limit_per_sec=4.0,
        kiwoom_rest_burst_capacity=6,
        llm_provider=LLMProviderType.GEMINI,
        llm_model="gemini-helium",
        gemini_api_key="dummy-gemini-key",
        dashboard_enabled=False,
    )
    strategy_cond = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    orch_cond = TradingOrchestrator(
        settings=settings_cond,
        strategy=strategy_cond,
        record_ticks=True,
        enable_dashboard=False,
        export_dir=tmp_path / "exports_cond",
    )

    await orch_cond.setup(connect_external=False)
    try:
        assert isinstance(orch_cond.rate_limiter, PriorityTokenBucketLimiter)
        assert orch_cond.rate_limiter.rate_per_sec == pytest.approx(4.0)
        assert orch_cond.rate_limiter.capacity == pytest.approx(6.0)
        assert isinstance(orch_cond.rest_client, KiwoomRESTClient)
        assert isinstance(orch_cond.ws_client, KiwoomWSClient)
        assert isinstance(orch_cond.broker, KiwoomBroker)
        assert isinstance(orch_cond.condition_screener, ConditionSearchScreener)
        assert orch_cond.ranking_screener is None
        assert isinstance(orch_cond.watchlist, WatchlistManager)
        assert isinstance(orch_cond.market_data, MarketDataEngine)
        assert isinstance(orch_cond.position_monitor, PositionMonitor)
        assert isinstance(orch_cond.risk_manager, RiskManager)
        assert isinstance(orch_cond.llm_provider, GeminiProvider)
        assert isinstance(orch_cond.agent, LLMDecisionAgent)
        assert isinstance(orch_cond.recorder, TickRecorder)
        assert orch_cond.dashboard_app is not None
    finally:
        await orch_cond.shutdown()

    # 2. Hybrid mode (also exercises RankingRestScreener) + OpenAICompatibleProvider
    settings_hybrid = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "paper_hybrid.db",
        kiwoom_app_key="dummy-app-key",
        kiwoom_app_secret="dummy-app-secret",
        llm_provider=LLMProviderType.OPENAI_COMPAT,
        llm_model="gpt-4o-mini",
        openai_api_key="dummy-openai-key",
        dashboard_enabled=False,
    )
    strategy_hybrid = strategy_cond.model_copy(
        update={
            "screener": strategy_cond.screener.model_copy(update={"mode": ScreenerMode.HYBRID})
        }
    )
    orch_hybrid = TradingOrchestrator(
        settings=settings_hybrid,
        strategy=strategy_hybrid,
        enable_dashboard=False,
        export_dir=tmp_path / "exports_hybrid",
    )

    await orch_hybrid.setup(connect_external=False)
    try:
        assert isinstance(orch_hybrid.rate_limiter, PriorityTokenBucketLimiter)
        assert isinstance(orch_hybrid.ranking_screener, RankingRestScreener)
        assert isinstance(orch_hybrid.condition_screener, ConditionSearchScreener)
        assert isinstance(orch_hybrid.llm_provider, OpenAICompatibleProvider)
    finally:
        await orch_hybrid.shutdown()


@pytest.mark.asyncio
async def test_paper_mode_full_startup_reconcile_ws_login_and_shutdown_with_mock_transports(
    tmp_path: Path,
) -> None:
    """Exercise full BOT_MODE=paper startup (OAuth, kt00001/kt00018, WS LOGIN/00/04/CNSR) via mock transports."""

    def _mock_rest_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        api_id = request.headers.get("api-id", "")
        if path == "/oauth2/token":
            return httpx.Response(
                200,
                json={"return_code": 0, "token": "mock-paper-token", "expires_in": 3600},
            )
        if api_id == "kt00001":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "entr": "10000000",
                    "ord_alow_amt": "9500000",
                    "d1_entra": "10000000",
                    "d2_entra": "10000000",
                },
            )
        if api_id == "kt00018":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "acnt_evlt_remn_indv_tot": [
                        {
                            "stk_cd": "A005930",
                            "rmnd_qty": "10",
                            "pur_pric": "70000",
                            "cur_prc": "+70500",
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"return_code": -1, "return_msg": f"Unexpected {path}/{api_id}"})

    fake_ws = _FakePaperWS()

    @asynccontextmanager
    async def _fake_connect(url: str, **kwargs: Any):  # noqa: ANN202
        del url, kwargs
        try:
            yield fake_ws
        finally:
            await fake_ws.close()

    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "paper_full.db",
        kiwoom_app_key="dummy-app-key",
        kiwoom_app_secret="dummy-app-secret",
        kiwoom_account_no="81234567-01",
        llm_provider=LLMProviderType.GEMINI,
        llm_model="gemini-helium",
        gemini_api_key="dummy-gemini-key",
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    # Widen condition active window to 00:00~23:59 so CNSRREQ runs regardless of test clock hour
    widened_conditions = [
        rule.model_copy(update={"active_from": "00:00", "active_to": "23:59"})
        for rule in strategy.screener.conditions
    ]
    strategy = strategy.model_copy(
        update={
            "screener": strategy.screener.model_copy(update={"conditions": widened_conditions}),
            "market_data": strategy.market_data.model_copy(update={"record_ticks_in_paper": False}),
        }
    )

    async with httpx.AsyncClient(
        base_url=settings.effective_kiwoom_rest_url,
        transport=httpx.MockTransport(_mock_rest_handler),
    ) as mock_http:
        orch = TradingOrchestrator(
            settings=settings,
            strategy=strategy,
            enable_dashboard=False,
            export_dir=tmp_path / "exports_full",
            http_client=mock_http,
            ws_connect_fn=_fake_connect,
        )
        await orch.setup(connect_external=True)
        try:
            # Startup kt00018 reconciled existing holding 005930 and protected it in Watchlist
            assert "005930" in orch.position_monitor.positions
            assert orch.position_monitor.positions["005930"].quantity == 10
            assert "005930" in orch.watchlist.held_symbols
            assert "005930" in orch.watchlist.active_watchlist

            # WS connected, subscribed account streams 00/04, and registered TAPE_EARLY_BREAK
            assert orch.ws_client is not None
            assert orch.ws_client.is_connected is True
            assert "TAPE_EARLY_BREAK" in orch.ws_client.active_condition_names
            assert "000660" in orch.watchlist.active_watchlist

            sent_trnms = [str(f.get("trnm", "")).upper() for f in fake_ws.sent_frames]
            assert "LOGIN" in sent_trnms
            assert "CNSRLST" in sent_trnms
            assert "CNSRREQ" in sent_trnms
            assert "REG" in sent_trnms
        finally:
            report = await orch.shutdown()

        assert report.mode == "paper"
        assert report.csv_export_path is not None
        assert report.csv_export_path.exists()


@pytest.mark.asyncio
async def test_init_failure_after_db_connect_closes_db_and_leaves_no_lingering_threads(
    tmp_path: Path,
) -> None:
    """If setup() fails AFTER SQLite opens, finally closes DB/aiosqlite thread and propagates error."""

    def _failing_rest(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"return_code": -1, "return_msg": "server boom"})

    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "fail_init.db",
        kiwoom_app_key="dummy-app-key",
        kiwoom_app_secret="dummy-app-secret",
        llm_provider=LLMProviderType.GEMINI,
        llm_model="gemini-helium",
        gemini_api_key="dummy-gemini-key",
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")

    async with httpx.AsyncClient(
        base_url=settings.effective_kiwoom_rest_url,
        transport=httpx.MockTransport(_failing_rest),
    ) as failing_http:
        orch = TradingOrchestrator(
            settings=settings,
            strategy=strategy,
            enable_dashboard=False,
            export_dir=tmp_path / "exports_fail",
            http_client=failing_http,
        )
        with pytest.raises(Exception, match="500|OAuth"):
            await orch.run()

        # DB connection (and its non-daemon aiosqlite worker thread) MUST already be closed
        assert orch._db is not None
        assert orch._db._conn is None
        assert _lingering_non_daemon_threads() == []


def test_cli_subprocess_exits_immediately_with_code_1_on_init_failure(tmp_path: Path) -> None:
    """Real subprocess exits immediately with code 1 (no hang from aiosqlite thread) when init/startup fails."""
    # Case 1: Replay file missing (fails after DB connect)
    proc_missing = subprocess.run(
        [
            sys.executable,
            "-m",
            "tape_pilot.main",
            "--mode",
            "replay",
            "--replay-file",
            str(tmp_path / "does_not_exist.jsonl"),
            "--db-path",
            str(tmp_path / "sub_missing.db"),
            "--no-dashboard",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert proc_missing.returncode == 1
    assert "[ERROR]" in proc_missing.stderr

    # Case 2: Simulated constructor failure mid-setup AFTER Database.connect() opens aiosqlite worker thread
    crash_script = (
        "import tape_pilot.main as m; "
        "orig = m.PriorityTokenBucketLimiter; "
        "def boom(**kw): raise TypeError('simulated init crash after db connect'); "
        "m.PriorityTokenBucketLimiter = boom; "
        "m._finalize_process_exit(m.cli(["
        "'--mode', 'paper', '--no-dashboard', '--db-path', "
        f"{str(tmp_path / 'sub_crash.db')!r}"
        "]))"
    )
    proc_crash = subprocess.run(
        [sys.executable, "-c", crash_script],
        cwd=str(REPO_ROOT),
        env={
            "PATH": "",
            "BOT_MODE": "paper",
            "KIWOOM_APP_KEY": "dummy-key",
            "KIWOOM_APP_SECRET": "dummy-secret",
            "LLM_PROVIDER": "mock",
            "DASHBOARD_ENABLED": "false",
        },
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert proc_crash.returncode == 1
    assert "simulated init crash after db connect" in proc_crash.stderr
    # Clean teardown closed aiosqlite cleanly without needing forced os._exit warning
    assert "Forcing exit" not in proc_crash.stderr

