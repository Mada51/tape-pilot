"""Comprehensive unit & integration tests for PR #8 Dual-Client Read-Only, Shadow Virtual Broker, and Global REST Pacing."""

from __future__ import annotations

import asyncio
import io
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from tape_pilot.config import (
    DEFAULT_LIVE_REST_URL,
    DEFAULT_LIVE_WS_URL,
    DEFAULT_MOCK_REST_URL,
    DEFAULT_MOCK_WS_URL,
    AppSettings,
    BotMode,
    ExecutionBackend,
    LLMProviderType,
    MarketDataSource,
    ProgramSupplyConfig,
    load_strategy_config,
)
from tape_pilot.execution.kiwoom_broker import KiwoomBroker
from tape_pilot.execution.virtual_broker import VirtualShadowBroker
from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.exceptions import KiwoomOrderError, ReadOnlyClientError
from tape_pilot.kiwoom.rate_limiter import PriorityTokenBucketLimiter
from tape_pilot.kiwoom.rest_client import KiwoomRESTClient
from tape_pilot.kiwoom.schemas import (
    PATH_ORDER,
    TR_ORDER_AMEND,
    TR_ORDER_BUY,
    TR_ORDER_CANCEL,
    TR_ORDER_SELL,
)
from tape_pilot.kiwoom.ws_client import KiwoomWSClient
from tape_pilot.llm_agent.prompts import format_multifactor_summary
from tape_pilot.main import TradingOrchestrator
from tape_pilot.market_data.supply import ProgramSupplyCache
from tape_pilot.models.decision import OrderType
from tape_pilot.models.market import (
    FeatureSnapshot,
    OrderbookFeatures,
    OrderbookLevel,
    OrderbookSnapshot,
    PriceContextFeatures,
    TradeDirection,
    TradeFlowFeatures,
    TradeTick,
)
from tape_pilot.models.order import CloseReason, OrderIntent, OrderSide
from tape_pilot.risk.position_monitor import PositionMonitor

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StubAuth:
    async def get_token(self, *, force_refresh: bool = False) -> str:
        del force_refresh
        return "stub-access-token"

    def invalidate(self, *, expected_token: str | None = None) -> None:
        del expected_token

    async def close(self) -> None:
        return None


class _FakeWS:
    """In-memory fake Kiwoom WebSocket recording every outbound frame."""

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
                            ["101", "TAPE_EARLY_BREAK"],
                            ["102", "TAPE_GAP_NEW_HIGH"],
                            ["103", "TAPE_PULLBACK_REBREAK"],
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
                        "seq": frame.get("seq", "101"),
                        "data": [{"jmcode": "A005930"}],
                    }
                )
            )

    async def recv(self) -> str:
        msg = await self._incoming.get()
        if msg is None:
            raise RuntimeError("fake ws closed")
        return msg

    def __aiter__(self) -> _FakeWS:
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


# ---------------------------------------------------------------------------
# 1. Physical Read-Only Safety Guards (REST & WS & Broker)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_only_rest_client_blocks_all_order_trs_and_ordr_path_before_network() -> None:
    """Read-only KiwoomRESTClient must raise ReadOnlyClientError with 0 HTTP calls on any order TR or /api/dostk/ordr."""
    network_calls: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        network_calls.append((request.url.path, request.headers.get("api-id", "")))
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "ro-token", "expires_in": 3600})
        if request.headers.get("api-id") == "ka10010":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "dfrt_trst_netprps_amt": "+10",
                    "ndiffpro_trst_netprps_amt": "+200",
                },
            )
        return httpx.Response(200, json={"return_code": 0})

    async with httpx.AsyncClient(
        base_url=DEFAULT_LIVE_REST_URL,
        transport=httpx.MockTransport(_handler),
    ) as http:
        auth = KiwoomAuthManager(
            base_url=DEFAULT_LIVE_REST_URL,
            app_key="real-ro-key",
            app_secret="real-ro-secret",
            http_client=http,
        )
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=100)
        client = KiwoomRESTClient(
            base_url=DEFAULT_LIVE_REST_URL,
            auth=auth,
            rate_limiter=limiter,
            read_only=True,
            min_request_interval_sec=0.0,
            http_client=http,
        )
        try:
            # High-level order helper methods (even with invalid qty/order_no) MUST raise ReadOnlyClientError first
            with pytest.raises(ReadOnlyClientError):
                await client.place_buy_order(symbol="005930", quantity=10, order_type=OrderType.MARKET)
            with pytest.raises(ReadOnlyClientError):
                await client.place_sell_order(symbol="005930", quantity=0, order_type=OrderType.MARKET)
            with pytest.raises(ReadOnlyClientError):
                await client.amend_order(orig_order_no="", symbol="005930", quantity=1, price=70000)
            with pytest.raises(ReadOnlyClientError):
                await client.cancel_order(orig_order_no="", symbol="005930")

            # Raw request() with any blocked TR or /api/dostk/ordr path
            for tr in (TR_ORDER_BUY, TR_ORDER_SELL, TR_ORDER_AMEND, TR_ORDER_CANCEL, "KT10000"):
                with pytest.raises(ReadOnlyClientError):
                    await client.request(api_id=tr, path="/api/dostk/other", payload={})

            with pytest.raises(ReadOnlyClientError):
                await client.request(api_id="ka99999", path=PATH_ORDER, payload={})
            with pytest.raises(ReadOnlyClientError):
                await client.request(api_id="ka99999", path=f"{PATH_ORDER}/sub", payload={})

            # ZERO HTTP requests (not even OAuth token issuance!) may have been attempted
            assert network_calls == []

            # Legitimate market-data read TR still succeeds
            data = await client.get_sector_program_flow(symbol="005930")
            assert data["ndiffpro_trst_netprps_amt"] == "+200"
            assert [api for _, api in network_calls] == ["", "ka10010"]
        finally:
            await client.close()
            await limiter.close()
            await auth.close()


@pytest.mark.asyncio
async def test_read_only_ws_client_blocks_account_streams() -> None:
    ws = KiwoomWSClient(
        ws_url=DEFAULT_LIVE_WS_URL,
        auth=_StubAuth(),  # type: ignore[arg-type]
        read_only=True,
    )
    assert ws.read_only is True
    assert ws.ws_url == DEFAULT_LIVE_WS_URL
    with pytest.raises(ReadOnlyClientError):
        await ws.enable_account_streams()


def test_kiwoom_broker_fail_fast_on_real_url_and_readonly_clients() -> None:
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    monitor = PositionMonitor(strategy)
    limiter = PriorityTokenBucketLimiter(rate_per_sec=10.0, capacity=10)

    real_rest = KiwoomRESTClient(
        base_url=DEFAULT_LIVE_REST_URL,
        auth=_StubAuth(),  # type: ignore[arg-type]
        rate_limiter=limiter,
        read_only=False,
    )
    mock_rest = KiwoomRESTClient(
        base_url=DEFAULT_MOCK_REST_URL,
        auth=_StubAuth(),  # type: ignore[arg-type]
        rate_limiter=limiter,
        read_only=False,
    )
    ro_mock_rest = KiwoomRESTClient(
        base_url=DEFAULT_MOCK_REST_URL,
        auth=_StubAuth(),  # type: ignore[arg-type]
        rate_limiter=limiter,
        read_only=True,
    )
    real_ws = KiwoomWSClient(
        ws_url=DEFAULT_LIVE_WS_URL,
        auth=_StubAuth(),  # type: ignore[arg-type]
        read_only=False,
    )
    ro_mock_ws = KiwoomWSClient(
        ws_url=DEFAULT_MOCK_WS_URL,
        auth=_StubAuth(),  # type: ignore[arg-type]
        read_only=True,
    )

    # Non-live mode MUST reject api.kiwoom.com REST URL
    with pytest.raises(KiwoomOrderError, match="api.kiwoom.com"):
        KiwoomBroker(
            strategy=strategy,
            rest_client=real_rest,
            position_monitor=monitor,
            allow_live_url=False,
        )

    # Non-live mode MUST reject api.kiwoom.com WS URL
    with pytest.raises(KiwoomOrderError, match="api.kiwoom.com"):
        KiwoomBroker(
            strategy=strategy,
            rest_client=mock_rest,
            position_monitor=monitor,
            ws_client=real_ws,
            allow_live_url=False,
        )

    # Read-only REST or WS client MUST be rejected by broker
    with pytest.raises(ReadOnlyClientError):
        KiwoomBroker(
            strategy=strategy,
            rest_client=ro_mock_rest,
            position_monitor=monitor,
        )
    with pytest.raises(ReadOnlyClientError):
        KiwoomBroker(
            strategy=strategy,
            rest_client=mock_rest,
            position_monitor=monitor,
            ws_client=ro_mock_ws,
        )

    # Explicit live mode opt-in allows real URL
    live_broker = KiwoomBroker(
        strategy=strategy,
        rest_client=real_rest,
        position_monitor=monitor,
        ws_client=real_ws,
        allow_live_url=True,
    )
    assert live_broker is not None


# ---------------------------------------------------------------------------
# 2. Global REST Request Pacing (asyncio.Lock)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rest_client_global_pacing_defaults_and_serializes_concurrent_loops() -> None:
    """Concurrent REST calls (ka90008, ka20001, kt00001) must be serialized by min_request_interval_sec."""
    fake_now = 100.0
    sleep_calls: list[float] = []
    dispatch_times: list[tuple[str, float]] = []

    def _clock() -> float:
        return fake_now

    async def _fake_sleep(delay: float) -> None:
        nonlocal fake_now
        sleep_calls.append(delay)
        fake_now += delay

    def _handler(request: httpx.Request) -> httpx.Response:
        api_id = request.headers.get("api-id", "")
        dispatch_times.append((api_id, fake_now))
        return httpx.Response(
            200,
            json={
                "return_code": 0,
                "entr": "10000000",
                "ord_alow_amt": "10000000",
                "stk_tm_prm_trde_trnsn": [],
            },
        )

    limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=100)
    async with httpx.AsyncClient(
        base_url=DEFAULT_MOCK_REST_URL,
        transport=httpx.MockTransport(_handler),
    ) as http:
        mock_client = KiwoomRESTClient(
            base_url=DEFAULT_MOCK_REST_URL,
            auth=_StubAuth(),  # type: ignore[arg-type]
            rate_limiter=limiter,
            http_client=http,
            sleep=_fake_sleep,
            clock=_clock,
        )
        real_client = KiwoomRESTClient(
            base_url=DEFAULT_LIVE_REST_URL,
            auth=_StubAuth(),  # type: ignore[arg-type]
            rate_limiter=limiter,
            read_only=True,
            http_client=http,
            sleep=_fake_sleep,
            clock=_clock,
        )
        # Verify default pacing intervals: 0.50s mock, 0.25s real
        assert mock_client.min_request_interval_sec == pytest.approx(0.50)
        assert real_client.min_request_interval_sec == pytest.approx(0.25)

        try:
            # Fire 3 different async TR loops simultaneously against mock_client
            await asyncio.gather(
                mock_client.get_symbol_program_trend(symbol="005930", date="20261224"),
                mock_client.get_sector_index(mrkt_tp="2", inds_cd="201"),
                mock_client.get_account_summary(),
            )
            assert len(dispatch_times) == 3
            times = [t for _, t in dispatch_times]
            assert times[1] - times[0] == pytest.approx(0.50)
            assert times[2] - times[1] == pytest.approx(0.50)
            assert len(sleep_calls) == 2
            assert all(d == pytest.approx(0.50) for d in sleep_calls)
        finally:
            await mock_client.close()
            await real_client.close()
            await limiter.close()


# ---------------------------------------------------------------------------
# 3. Single-Key Backwards Compatibility vs Dual-Client Isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_key_paper_backwards_compatibility(tmp_path: Path) -> None:
    """When KIWOOM_DATA_* are unset, paper mode shares one REST/WS stack and keeps ka10010 off."""
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "legacy_paper.db",
        kiwoom_app_key="paper-only-key",
        kiwoom_app_secret="paper-only-secret",
        llm_provider=LLMProviderType.MOCK,
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        enable_dashboard=False,
        export_dir=tmp_path / "exports",
    )
    await orch.setup(connect_external=False)
    try:
        assert orch.market_data_source == MarketDataSource.PAPER
        assert orch.execution_backend == ExecutionBackend.KIWOOM_PAPER
        assert orch.data_rest_client is orch.trade_rest_client
        assert orch.data_ws_client is orch.trade_ws_client
        assert orch.data_rest_client is not None
        assert orch.data_rest_client.base_url == DEFAULT_MOCK_REST_URL
        assert orch.data_rest_client.read_only is False
        assert orch.data_rest_client.min_request_interval_sec == pytest.approx(0.50)
        assert isinstance(orch.broker, KiwoomBroker)
        assert orch.supply_cache is not None
        assert orch.supply_cache.effective_fetch_ka10010 is False

        client = TestClient(orch.dashboard_app)
        status = client.get("/api/state").json()["status"]
        assert status["market_data_source"] == "paper"
        assert status["execution_backend"] == "kiwoom_paper"
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_dual_client_real_readonly_plus_kiwoom_paper_full_isolation(tmp_path: Path) -> None:
    """Dual-Client splits real_readonly data (api.kiwoom.com, read_only=True) from paper trade (mockapi.kiwoom.com)."""
    data_requests: list[tuple[str, str, dict[str, Any]]] = []
    trade_requests: list[tuple[str, str, dict[str, Any]]] = []

    def _data_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        api_id = request.headers.get("api-id", "")
        data_requests.append((request.url.path, api_id, body))
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "real-ro-token", "expires_in": 3600})
        if api_id == "ka20001":
            return httpx.Response(200, json={"return_code": 0, "cur_prc": "+355.50", "flu_rt": "+0.45"})
        if api_id == "ka90008":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "stk_tm_prm_trde_trnsn": [
                        {"tm": "091000", "prm_netprps_amt": "+150"},
                        {"tm": "090500", "prm_netprps_amt": "+100"},
                    ],
                },
            )
        if api_id == "ka10010":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "dfrt_trst_netprps_amt": "--10",
                    "ndiffpro_trst_netprps_amt": "+160",
                },
            )
        return httpx.Response(200, json={"return_code": 0})

    def _trade_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        api_id = request.headers.get("api-id", "")
        trade_requests.append((request.url.path, api_id, body))
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "paper-trade-token", "expires_in": 3600})
        if api_id == "kt00001":
            return httpx.Response(200, json={"return_code": 0, "entr": "10000000", "ord_alow_amt": "10000000"})
        if api_id == "kt00018":
            return httpx.Response(200, json={"return_code": 0, "acnt_evlt_remn_indv_tot": []})
        return httpx.Response(200, json={"return_code": 0})

    data_ws = _FakeWS()
    trade_ws = _FakeWS()

    @asynccontextmanager
    async def _connect_data(url: str, **kwargs: Any):  # noqa: ANN202
        del kwargs
        assert url == DEFAULT_LIVE_WS_URL
        try:
            yield data_ws
        finally:
            await data_ws.close()

    @asynccontextmanager
    async def _connect_trade(url: str, **kwargs: Any):  # noqa: ANN202
        del kwargs
        assert url == DEFAULT_MOCK_WS_URL
        try:
            yield trade_ws
        finally:
            await trade_ws.close()

    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "dual_client.db",
        kiwoom_app_key="paper-trade-key",
        kiwoom_app_secret="paper-trade-secret",
        kiwoom_data_app_key="real-data-key",
        kiwoom_data_app_secret="real-data-secret",
        kiwoom_data_env="real",
        llm_provider=LLMProviderType.MOCK,
        dashboard_enabled=False,
    )
    base_strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    strategy = base_strategy.model_copy(
        update={
            "kiwoom": base_strategy.kiwoom.model_copy(
                update={
                    "market_data_source": MarketDataSource.REAL_READONLY,
                    "mock_min_request_interval_sec": 0.0,
                    "real_min_request_interval_sec": 0.0,
                }
            ),
            "screener": base_strategy.screener.model_copy(
                update={
                    "conditions": [
                        r.model_copy(update={"active_from": "00:00", "active_to": "23:59"})
                        for r in base_strategy.screener.conditions
                    ]
                }
            ),
            "program_supply": base_strategy.program_supply.model_copy(
                update={"symbol_poll_pacing_seconds": 0.0}
            ),
            "market_data": base_strategy.market_data.model_copy(
                update={"record_ticks_in_paper": False}
            ),
        }
    )

    async with (
        httpx.AsyncClient(base_url=DEFAULT_LIVE_REST_URL, transport=httpx.MockTransport(_data_handler)) as data_http,
        httpx.AsyncClient(base_url=DEFAULT_MOCK_REST_URL, transport=httpx.MockTransport(_trade_handler)) as trade_http,
    ):
        orch = TradingOrchestrator(
            settings=settings,
            strategy=strategy,
            enable_dashboard=False,
            export_dir=tmp_path / "exports",
            http_client=data_http,
            ws_connect_fn=_connect_data,
            trade_http_client=trade_http,
            trade_ws_connect_fn=_connect_trade,
        )
        await orch.setup(connect_external=True)
        try:
            assert orch.data_rest_client is not None
            assert orch.trade_rest_client is not None
            assert orch.data_rest_client is not orch.trade_rest_client
            assert orch.data_ws_client is not orch.trade_ws_client

            assert orch.data_rest_client.base_url == DEFAULT_LIVE_REST_URL
            assert orch.data_rest_client.read_only is True
            assert orch.trade_rest_client.base_url == DEFAULT_MOCK_REST_URL
            assert orch.trade_rest_client.read_only is False

            # Separate OAuth credentials were sent to their respective endpoints
            data_oauth = [b for p, _, b in data_requests if p == "/oauth2/token"]
            trade_oauth = [b for p, _, b in trade_requests if p == "/oauth2/token"]
            assert data_oauth[0]["appkey"] == "real-data-key"
            assert trade_oauth[0]["appkey"] == "paper-trade-key"

            # Account streams (00/04) registered ONLY on trade_ws, NEVER on data_ws
            data_reg_types = {
                t
                for f in data_ws.sent_frames
                if f.get("trnm") == "REG"
                for d in f.get("data", [])
                for t in d.get("type", [])
            }
            trade_reg_types = {
                t
                for f in trade_ws.sent_frames
                if f.get("trnm") == "REG"
                for d in f.get("data", [])
                for t in d.get("type", [])
            }
            assert "00" not in data_reg_types and "04" not in data_reg_types
            assert {"00", "04"}.issubset(trade_reg_types)

            # CNSRLST/CNSRREQ sent ONLY to data_ws
            assert any(f.get("trnm") == "CNSRLST" for f in data_ws.sent_frames)
            assert not any(f.get("trnm") == "CNSRLST" for f in trade_ws.sent_frames)

            # ka10010 auto-enabled on real_readonly and populated arb/non-arb in ProgramSupplyCache
            assert orch.supply_cache is not None
            assert orch.supply_cache.effective_fetch_ka10010 is True
            sup = orch.supply_cache.get("005930")
            assert sup.arb_net_buy_krw == -10_000_000
            assert sup.non_arb_net_buy_krw == 160_000_000

            # Physical read-only guard on data_rest_client blocks order calls before hitting data_http
            before_count = len(data_requests)
            with pytest.raises(ReadOnlyClientError):
                await orch.data_rest_client.place_buy_order(symbol="005930", quantity=1)
            assert len(data_requests) == before_count

            # Dashboard /api/state exposes topology
            await orch._refresh_dashboard_state(emit=False)
            client = TestClient(orch.dashboard_app)
            status = client.get("/api/state").json()["status"]
            assert status["market_data_source"] == "real_readonly"
            assert status["execution_backend"] == "kiwoom_paper"
            assert status["ws_connected"] is True
        finally:
            await orch.shutdown()


# ---------------------------------------------------------------------------
# 4. Auto-Enabled ka10010 on real_readonly & LLM [수급] Prompt Injection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_supply_cache_auto_enables_ka10010_on_real_readonly_and_formats_prompt() -> None:
    """real_readonly auto-parses ka10010 arb/non-arb (with double-sign + million KRW) into [수급]; paper skips it."""

    class _FakeSupplyREST:
        def __init__(self) -> None:
            self.ka10010_calls = 0

        async def get_symbol_program_trend(self, *, symbol: str, date: str, amt_qty_tp: str = "1") -> dict[str, Any]:
            del symbol, date, amt_qty_tp
            return {
                "return_code": 0,
                "stk_tm_prm_trde_trnsn": [
                    {"tm": "093000", "prm_netprps_amt": "+320"},
                    {"tm": "092500", "prm_netprps_amt": "+220"},
                ],
            }

        async def get_sector_program_flow(self, *, symbol: str) -> dict[str, Any]:
            del symbol
            self.ka10010_calls += 1
            return {
                "return_code": 0,
                "dfrt_trst_netprps_amt": "--20",
                "ndiffpro_trst_netprps_amt": "++340",
            }

    now = datetime(2026, 12, 24, 0, 30, 0, tzinfo=UTC)
    rest_paper = _FakeSupplyREST()
    cache_paper = ProgramSupplyCache(
        ProgramSupplyConfig(symbol_poll_pacing_seconds=0.0),  # fetch_sector_program_detail=None (auto)
        rest_client=rest_paper,
        market_data_source=MarketDataSource.PAPER,
    )
    snaps_paper = await cache_paper.poll_symbols(["005930"], now=now)
    assert rest_paper.ka10010_calls == 0
    assert snaps_paper["005930"].program_net_buy_krw == 320_000_000
    assert snaps_paper["005930"].non_arb_net_buy_krw is None
    assert snaps_paper["005930"].arb_net_buy_krw is None

    rest_real = _FakeSupplyREST()
    cache_real = ProgramSupplyCache(
        ProgramSupplyConfig(symbol_poll_pacing_seconds=0.0),
        rest_client=rest_real,
        market_data_source=MarketDataSource.REAL_READONLY,
    )
    snaps_real = await cache_real.poll_symbols(["005930"], now=now)
    assert rest_real.ka10010_calls == 1
    snap_real = snaps_real["005930"]
    assert snap_real.program_net_buy_krw == 320_000_000
    assert snap_real.arb_net_buy_krw == -20_000_000
    assert snap_real.non_arb_net_buy_krw == 340_000_000
    assert snap_real.program_delta_5m_krw == 100_000_000

    # Verify LLM [수급] summary line reflects real arb & non-arb breakdown
    feat = FeatureSnapshot(
        symbol="005930",
        timestamp=now,
        orderbook=OrderbookFeatures(),
        trade_flow=TradeFlowFeatures(),
        price_context=PriceContextFeatures(),
        program_supply=snap_real,
    )
    summary_lines = format_multifactor_summary(feat).splitlines()
    assert len(summary_lines) == 3
    assert "[수급]" in summary_lines[2]
    assert "프로그램=+3.2억" in summary_lines[2]
    assert "차익=-0.2억" in summary_lines[2]
    assert "비차익=+3.4억" in summary_lines[2]
    assert "최근5m증감=+1.0억" in summary_lines[2]


# ---------------------------------------------------------------------------
# 5. Shadow Virtual Execution Backend (execution.backend=virtual)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_virtual_shadow_backend_realtime_buy_fill_close_accounting_and_sqlite(tmp_path: Path) -> None:
    """execution.backend=virtual runs with trade_rest=None/trade_ws=None, matches 0B/0D fills, and writes SQLite & /api/state."""
    # Notice: NO KIWOOM_APP_KEY / KIWOOM_APP_SECRET needed in virtual shadow mode!
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "shadow_virtual.db",
        kiwoom_data_app_key="real-ro-only-key",
        kiwoom_data_app_secret="real-ro-only-secret",
        kiwoom_data_env="real",
        llm_provider=LLMProviderType.MOCK,
        dashboard_enabled=False,
    )
    base_strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    strategy = base_strategy.model_copy(
        update={
            "kiwoom": base_strategy.kiwoom.model_copy(
                update={"market_data_source": MarketDataSource.REAL_READONLY}
            ),
            "execution": base_strategy.execution.model_copy(
                update={
                    "backend": ExecutionBackend.VIRTUAL,
                    "initial_paper_cash_krw": 10_000_000,
                    "buy_fee_rate": 0.00015,
                    "sell_fee_rate": 0.00015,
                    "sell_tax_rate": 0.0018,
                }
            ),
        }
    )

    t0 = datetime(2026, 12, 24, 0, 10, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 24, 0, 11, 0, tzinfo=UTC)
    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        enable_dashboard=False,
        export_dir=tmp_path / "exports",
        clock=lambda: t1,
    )
    await orch.setup(connect_external=False)
    try:
        assert isinstance(orch.broker, VirtualShadowBroker)
        assert orch.broker.is_shadow_mode is True
        assert orch.data_rest_client is not None and orch.data_rest_client.read_only is True
        assert orch.data_ws_client is not None and orch.data_ws_client.read_only is True
        assert orch.trade_rest_client is None
        assert orch.trade_ws_client is None

        # Feed live 0D orderbook (best_bid=70000, best_ask=70100) + 0B tick
        ob_entry = OrderbookSnapshot(
            symbol="005930",
            bids=[OrderbookLevel(price=70_000, quantity=500)],
            asks=[OrderbookLevel(price=70_100, quantity=400)],
            total_bid_qty=500,
            total_ask_qty=400,
            timestamp=t0,
        )
        await orch.handle_orderbook(ob_entry)
        await orch.handle_trade(
            TradeTick(
                symbol="005930",
                price=70_000,
                volume=50,
                direction=TradeDirection.BUY,
                timestamp=t0,
            )
        )

        # Execute virtual MARKET BUY (10 shares, expected=70000 -> fills at ask1=70100)
        buy_intent = OrderIntent(
            symbol="005930",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=10,
            expected_price=70_000,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
            detection_source="condition:TAPE_EARLY_BREAK",
            reason="shadow buy",
        )
        buy_rec = await orch._submit_intent(buy_intent, ts=t0)
        assert buy_rec.order_id.startswith("virt_")
        assert (buy_rec.kiwoom_ord_no or "").startswith("VIRTUAL-")
        assert buy_rec.filled_qty == 10
        assert buy_rec.avg_fill_price == pytest.approx(70_100.0)

        buy_notional = 70_100 * 10
        buy_fee = round(buy_notional * 0.00015, 2)
        assert orch.broker.cash_krw == int(round(10_000_000 - buy_notional - buy_fee))

        # Feed higher live 0D orderbook (best_bid=71000, best_ask=71100) and close position
        ob_exit = OrderbookSnapshot(
            symbol="005930",
            bids=[OrderbookLevel(price=71_000, quantity=600)],
            asks=[OrderbookLevel(price=71_100, quantity=500)],
            total_bid_qty=600,
            total_ask_qty=500,
            timestamp=t1,
        )
        await orch.handle_orderbook(ob_exit)
        close_intent = orch.position_monitor.request_close(
            "005930",
            expected_price=71_000,
            close_reason=CloseReason.HARD_TP,
            order_type=OrderType.MARKET,
            reason="shadow exit",
        )
        assert close_intent is not None
        sell_rec = await orch._submit_intent(close_intent, ts=t1)
        assert sell_rec.filled_qty == 10
        assert sell_rec.avg_fill_price == pytest.approx(71_000.0)

        sell_notional = 71_000 * 10
        sell_fee = round(sell_notional * 0.00015, 2)
        sell_tax = round(sell_notional * 0.0018, 2)
        expected_net_pnl = round((71_000 - 70_100) * 10 - buy_fee - sell_fee - sell_tax, 2)
        assert orch.broker.daily_realized_pnl_krw == pytest.approx(expected_net_pnl, abs=0.05)
        assert orch.broker.cash_krw == int(round(10_000_000 + expected_net_pnl))

        # Verify SQLite persistence (orders, fills, positions)
        summary = await orch.repository.get_daily_summary()
        assert summary.trade_count == 1
        assert summary.win_count == 1
        assert summary.total_realized_pnl_krw == pytest.approx(expected_net_pnl, abs=0.05)
        assert summary.avg_slippage_bps > 0.0  # buy slipped +100 KRW vs expected 70,000

        # Verify Dashboard /api/state exposes real_readonly + virtual
        await orch._refresh_dashboard_state(emit=False)
        client = TestClient(orch.dashboard_app)
        state = client.get("/api/state").json()
        assert state["status"]["market_data_source"] == "real_readonly"
        assert state["status"]["execution_backend"] == "virtual"
        assert state["summary"]["trade_count"] == 1
    finally:
        await orch.shutdown()


# ---------------------------------------------------------------------------
# 6. Read-Only Real Account Probe Script (scripts/probe_kiwoom_paper.py)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_kiwoom_real_readonly_mode_zero_orders_and_masks_secrets() -> None:
    """--data-source real_readonly probes only ka20001/ka10001/ka90008/ka10010/CNSRLST/0B/0D with zero orders/account TRs."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "probe_kiwoom_paper", REPO_ROOT / "scripts" / "probe_kiwoom_paper.py"
    )
    assert spec and spec.loader
    probe_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe_mod)

    called_api_ids: list[str] = []
    called_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        called_paths.append(request.url.path)
        api_id = request.headers.get("api-id", "")
        if api_id:
            called_api_ids.append(api_id)
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "REAL_SECRET_TOK_9999"})
        if api_id == "ka20001":
            return httpx.Response(200, json={"return_code": 0, "cur_prc": "+356.10", "flu_rt": "+0.50"})
        if api_id == "ka10001":
            return httpx.Response(200, json={"return_code": 0, "cur_prc": "+38000", "flu_rt": "+0.40"})
        if api_id == "ka90008":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "stk_tm_prm_trde_trnsn": [{"tm": "100000", "prm_netprps_amt": "+321"}],
                },
            )
        if api_id == "ka10010":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "dfrt_trst_netprps_amt": "--16",
                    "ndiffpro_trst_netprps_amt": "+250",
                },
            )
        return httpx.Response(404, json={"return_code": -1, "return_msg": "unexpected"})

    class _ProbeWS(_FakeWS):
        async def send(self, payload: str) -> None:
            await super().send(payload)
            frame = json.loads(payload)
            if str(frame.get("trnm", "")).upper() == "REG":
                await self._incoming.put(
                    json.dumps(
                        {
                            "trnm": "REAL",
                            "data": [
                                {
                                    "type": "0B",
                                    "item": "005930",
                                    "values": {
                                        "10": "+183300",
                                        "15": "+5",
                                        "13": "1000",
                                        "14": "183",
                                        "228": "110.0",
                                        "12": "+1.2",
                                    },
                                }
                            ],
                        }
                    )
                )

    fake_ws = _ProbeWS()

    @asynccontextmanager
    async def _ws_connect(url: str, **kwargs: Any):  # noqa: ANN202
        del kwargs
        assert url == DEFAULT_LIVE_WS_URL
        try:
            yield fake_ws
        finally:
            await fake_ws.close()

    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        kiwoom_app_key="PAPER_KEY_MASKME",
        kiwoom_app_secret="PAPER_SECRET_MASKME",
        kiwoom_data_app_key="REAL_DATA_KEY_MASKME",
        kiwoom_data_app_secret="REAL_DATA_SECRET_MASKME",
    )
    buf = io.StringIO()
    async with httpx.AsyncClient(
        base_url=DEFAULT_LIVE_REST_URL,
        transport=httpx.MockTransport(_handler),
    ) as http:
        result = await probe_mod.run_probe(
            settings=settings,
            symbol="005930",
            target_condition="TAPE_EARLY_BREAK",
            target_packets=1,
            ws_timeout_seconds=5.0,
            data_source="real_readonly",
            http_client=http,
            ws_connect_fn=_ws_connect,
            out=buf,
        )

        # Also assert _post_rest_probe refuses order TRs physically
        with pytest.raises(ReadOnlyClientError):
            await probe_mod._post_rest_probe(
                http=http,
                base_url=DEFAULT_LIVE_REST_URL,
                path=PATH_ORDER,
                api_id=TR_ORDER_BUY,
                token="tok",
                payload={},
                secrets=[],
                out=buf,
                label="forbidden",
            )

    assert result["data_source"] == "real_readonly"
    assert result["read_only"] is True
    assert result["rest_base_url"] == DEFAULT_LIVE_REST_URL
    assert result["ws_url"] == DEFAULT_LIVE_WS_URL
    assert result["step2_kt00001"] is None
    assert result["step3_kt00018"] is None
    assert result["step4_ka10032"] is None
    assert result["step4c_ka10010"]["parsed_ka10010_krw"] == {
        "arb_net_buy_krw": -16_000_000,
        "non_arb_net_buy_krw": 250_000_000,
    }
    assert result["step5_ws"]["condition_found"] is True
    assert result["step5_ws"]["condition_seq"] == "101"
    assert result["step5_ws"]["packets_received"] == 1

    # Strict read-only verification: ZERO orders, ZERO account balance TRs, ZERO 00/04 streams
    assert called_api_ids == ["ka20001", "ka10001", "ka90008", "ka10010"]
    assert PATH_ORDER not in called_paths
    assert "/api/dostk/acnt" not in called_paths

    # Secrets must NEVER appear in stdout
    printed = buf.getvalue()
    for secret in (
        "REAL_DATA_KEY_MASKME",
        "REAL_DATA_SECRET_MASKME",
        "REAL_SECRET_TOK_9999",
        "PAPER_KEY_MASKME",
        "PAPER_SECRET_MASKME",
    ):
        assert secret not in printed
