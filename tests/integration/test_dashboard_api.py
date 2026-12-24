"""Phase 6 integration tests for FastAPI dashboard, Vanilla assets, SSE /api/stream, and control endpoints."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from tape_pilot.config import AppSettings, BotMode, LLMProviderType, load_strategy_config
from tape_pilot.dashboard.app import create_dashboard_app
from tape_pilot.dashboard.state import DashboardStateStore
from tape_pilot.llm_agent.client import MockLLMClient
from tape_pilot.main import TradingOrchestrator
from tape_pilot.models.market import (
    ConditionAction,
    ConditionEvent,
    OrderbookLevel,
    OrderbookSnapshot,
    TradeDirection,
    TradeTick,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_KST = timezone(timedelta(hours=9))


async def _make_ready_orchestrator(tmp_path: Path) -> TradingOrchestrator:
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.REPLAY,
        llm_provider=LLMProviderType.MOCK,
        sqlite_db_path=tmp_path / "dash.db",
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        llm_provider=MockLLMClient(),
        enable_dashboard=False,
        export_dir=tmp_path / "exports",
    )
    await orch.setup()
    return orch


@pytest.mark.asyncio
async def test_dashboard_static_html_css_js_no_external_cdn(tmp_path: Path) -> None:
    """Dashboard serves pure Vanilla HTML/CSS/JS with zero external CDN links."""
    orch = await _make_ready_orchestrator(tmp_path)
    try:
        transport = httpx.ASGITransport(app=orch.dashboard_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_html = await client.get("/")
            assert r_html.status_code == 200
            html = r_html.text
            assert "tape-pilot" in html
            assert "/static/style.css" in html
            assert "/static/app.js" in html
            # Ensure zero external CDN script or stylesheet URLs
            assert "https://" not in html
            assert "http://" not in html

            r_css = await client.get("/static/style.css")
            assert r_css.status_code == 200
            assert "--bg:" in r_css.text

            r_js = await client.get("/static/app.js")
            assert r_js.status_code == 200
            assert "EventSource" in r_js.text
            assert "/api/stream" in r_js.text
            assert "/api/control/panic-close" in r_js.text
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_dashboard_api_state_and_sse_streaming(tmp_path: Path) -> None:
    """GET /api/state returns live panels and GET /api/stream emits valid SSE JSON frames."""
    store = DashboardStateStore(mode="paper", preset="aggressive", llm_model="gemini-helium")
    store.update_runtime(
        status_patch={
            "ws_connected": True,
            "active_conditions": ["TAPE_EARLY_BREAK"],
            "available_cash_krw": 8_000_000,
            "daily_realized_pnl_krw": 45_000.0,
        },
        watchlist=[
            {
                "symbol": "005930",
                "detection_source": "condition:TAPE_EARLY_BREAK",
                "detected_elapsed_sec": 12.0,
                "last_price": 71_000,
                "vwap_deviation_pct": 0.85,
                "bid_ask_ratio_5": 0.92,
                "buy_vol_ratio_10s": 0.78,
                "exec_strength_10s": 165.0,
                "tick_acceleration": 1.8,
                "ticks_per_sec_10s": 3.2,
                "last_trigger_status": "FIRED: ENTRY_FAST_TRACK -> BUY",
                "is_held": True,
            }
        ],
        positions=[
            {
                "symbol": "005930",
                "detection_source": "condition:TAPE_EARLY_BREAK",
                "quantity": 28,
                "entry_avg_price": 70_500.0,
                "current_price": 71_000.0,
                "unrealized_pnl_krw": 14_000.0,
                "unrealized_pnl_pct": 0.709,
                "highest_price": 71_100.0,
                "trailing_activated": True,
                "trailing_stop_pct": 0.5,
                "trailing_activation_pct": 0.6,
                "take_profit_pct": 1.5,
                "stop_loss_pct": 0.8,
                "state": "OPEN",
                "opened_at": "2026-12-23T09:05:07+09:00",
            }
        ],
    )
    store.record_decision(
        {
            "id": 1,
            "timestamp": "2026-12-23T09:05:07+09:00",
            "symbol": "005930",
            "trigger_type": "ENTRY_FAST_TRACK",
            "action": "BUY",
            "confidence": 0.84,
            "latency_ms": 420.5,
            "risk_approved": True,
            "risk_reject_reason": None,
            "reason": "매도벽 시장가 소화 및 돌파 가속",
        }
    )

    app = create_dashboard_app(store, stream_interval_seconds=0.05)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_health = await client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["ws_connected"] is True

        r_state = await client.get("/api/state")
        assert r_state.status_code == 200
        data = r_state.json()
        assert data["status"]["active_conditions"] == ["TAPE_EARLY_BREAK"]
        assert data["watchlist"][0]["symbol"] == "005930"
        assert data["positions"][0]["trailing_activated"] is True
        assert data["decisions"][0]["reason"] == "매도벽 시장가 소화 및 돌파 가속"

        # Consume 2 SSE events cleanly via max_events=2 while triggering a live push
        async def _push_update() -> None:
            await asyncio.sleep(0.02)
            store.set_new_buys_paused(True)

        pusher = asyncio.create_task(_push_update())
        sse_payloads: list[dict] = []
        async with client.stream("GET", "/api/stream?max_events=2&interval=0.1") as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    sse_payloads.append(json.loads(line[6:]))
        await pusher

        assert len(sse_payloads) == 2
        assert sse_payloads[0]["status"]["new_buys_paused"] is False
        assert sse_payloads[1]["status"]["new_buys_paused"] is True


@pytest.mark.asyncio
async def test_dashboard_three_manual_control_endpoints(tmp_path: Path) -> None:
    """All 3 POST control buttons (pause-buys, panic-close, export-csv) drive TradingOrchestrator."""
    orch = await _make_ready_orchestrator(tmp_path)
    try:
        # Seed a live condition, orderbook, tick, and open position in orchestrator
        ts = datetime(2026, 12, 23, 9, 10, 0, tzinfo=_KST)
        await orch.handle_condition(
            ConditionEvent(
                symbol="005930",
                condition_name="TAPE_EARLY_BREAK",
                seq="0",
                action=ConditionAction.INSERT,
                timestamp=ts,
            )
        )
        await orch.handle_orderbook(
            OrderbookSnapshot(
                symbol="005930",
                bids=[OrderbookLevel(price=71_000, quantity=4_000)],
                asks=[OrderbookLevel(price=71_100, quantity=4_000)],
                timestamp=ts,
            )
        )
        await orch.handle_trade(
            TradeTick(
                symbol="005930",
                price=71_000,
                volume=200,
                direction=TradeDirection.BUY,
                timestamp=ts,
            )
        )
        pos = orch.position_monitor.open_position(
            symbol="005930",
            quantity=20,
            entry_avg_price=70_500.0,
            detection_source="condition:TAPE_EARLY_BREAK",
            opened_at=ts,
        )
        pos.position_id = await orch.repository.open_position(pos)
        await orch._refresh_dashboard_state(emit=False)

        transport = httpx.ASGITransport(app=orch.dashboard_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Pause & resume new buys
            r_pause = await client.post("/api/control/pause-buys", json={"paused": True})
            assert r_pause.status_code == 200
            assert r_pause.json()["new_buys_paused"] is True
            assert orch.new_buys_paused is True

            r_resume = await client.post("/api/control/pause-buys", json={"paused": False})
            assert r_resume.status_code == 200
            assert r_resume.json()["new_buys_paused"] is False
            assert orch.new_buys_paused is False

            # 2. Panic Close all open positions at MARKET
            r_panic = await client.post("/api/control/panic-close")
            assert r_panic.status_code == 200
            panic_data = r_panic.json()
            assert panic_data["ok"] is True
            assert panic_data["closed_requested"] == 1
            assert panic_data["symbols"] == ["005930"]
            assert orch.position_monitor.positions == {}

            # Verify dashboard state reflects 0 positions now
            r_state = await client.get("/api/state")
            assert r_state.json()["positions"] == []

            # 3. Export daily CSV journal immediately
            r_csv = await client.post("/api/control/export-csv")
            assert r_csv.status_code == 200
            csv_data = r_csv.json()
            assert csv_data["ok"] is True
            assert csv_data["row_count"] == 1
            csv_path = Path(csv_data["path"])
            assert csv_path.exists()
            assert "005930" in csv_path.read_text(encoding="utf-8-sig")
    finally:
        await orch.shutdown()
