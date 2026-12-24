"""Unit tests for KiwoomWSClient (parsing 0B/0D/00/04, diff watchlist sync, reconnect recovery)."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.ws_client import KiwoomWSClient
from tape_pilot.models.market import OrderbookSnapshot, TradeDirection, TradeTick
from tape_pilot.models.order import BalanceEvent, FillEvent, OrderSide


class _FakeWebSocket:
    """In-memory async WebSocket mock supporting scripted incoming messages and forced drops."""

    def __init__(self, scripted_messages: list[dict[str, Any] | Exception]) -> None:
        self._queue: asyncio.Queue[dict[str, Any] | Exception | None] = asyncio.Queue()
        for item in scripted_messages:
            self._queue.put_nowait(item)
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def recv(self) -> str:
        item = await self._queue.get()
        if isinstance(item, Exception):
            raise item
        if item is None:
            raise ConnectionError("WebSocket closed")
        return json.dumps(item)

    async def close(self) -> None:
        self.closed = True
        self._queue.put_nowait(None)

    def push(self, frame: dict[str, Any] | Exception | None) -> None:
        self._queue.put_nowait(frame)

    def __aiter__(self) -> _FakeWebSocket:
        return self

    async def __anext__(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return json.dumps(item)


def _make_auth(http: httpx.AsyncClient) -> KiwoomAuthManager:
    return KiwoomAuthManager(
        base_url="https://mockapi.kiwoom.com",
        app_key="k",
        app_secret="s",
        http_client=http,
    )


@pytest.mark.asyncio
async def test_ws_parses_all_realtime_streams_and_echoes_ping() -> None:
    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"token": "ws-tok", "expires_in": 3600})

    ws1 = _FakeWebSocket(
        [
            {"trnm": "LOGIN", "return_code": 0, "return_msg": "OK"},
            {"trnm": "PING"},
            {
                "trnm": "REAL",
                "data": [
                    {
                        "type": "0B",
                        "item": "005930",
                        "values": {"10": "+75200", "15": "+120", "13": "500000", "228": "145.5", "12": "+2.31"},
                    },
                    {
                        "type": "0D",
                        "item": "005930",
                        "values": {
                            "41": "75300",
                            "61": "1000",
                            "51": "75200",
                            "71": "2500",
                            "121": "1000",
                            "125": "2500",
                        },
                    },
                    {
                        "type": "00",
                        "item": "A005930",
                        "values": {
                            "9203": "ORD-1",
                            "9001": "A005930",
                            "907": "2",
                            "913": "체결",
                            "900": "10",
                            "901": "75200",
                            "902": "0",
                            "910": "75200",
                            "911": "10",
                        },
                    },
                    {
                        "type": "04",
                        "item": "A005930",
                        "values": {
                            "9001": "A005930",
                            "930": "10",
                            "931": "75200",
                            "10": "75300",
                            "933": "10",
                            "8019": "0.13",
                        },
                    },
                ],
            },
        ]
    )

    @asynccontextmanager
    async def fake_connect(url: str, **kwargs: Any):
        yield ws1

    trades: list[TradeTick] = []
    orderbooks: list[OrderbookSnapshot] = []
    fills: list[FillEvent] = []
    balances: list[BalanceEvent] = []
    all_received = asyncio.Event()

    async def on_trade(ev: TradeTick) -> None:
        trades.append(ev)

    async def on_ob(ev: OrderbookSnapshot) -> None:
        orderbooks.append(ev)

    async def on_fill(ev: FillEvent) -> None:
        fills.append(ev)

    async def on_bal(ev: BalanceEvent) -> None:
        balances.append(ev)
        all_received.set()

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(auth_handler),
    ) as http:
        client = KiwoomWSClient(
            ws_url="wss://mockapi.kiwoom.com:10000/api/dostk/websocket",
            auth=_make_auth(http),
            connect_fn=fake_connect,
        )
        client.on_trade(on_trade)
        client.on_orderbook(on_ob)
        client.on_fill(on_fill)
        client.on_balance(on_bal)

        await client.enable_account_streams()
        await client.subscribe_symbols(["005930"])
        await client.start()
        await client.wait_connected(timeout=2.0)
        await asyncio.wait_for(all_received.wait(), timeout=2.0)

        # Verify diff-based watchlist swap removes 005930 before registering 000660
        removed, added = await client.sync_watchlist(["000660"])
        assert removed == ["005930"]
        assert added == ["000660"]
        await client.stop()

    assert len(trades) == 1
    assert trades[0].symbol == "005930"
    assert trades[0].price == 75_200
    assert trades[0].volume == 120
    assert trades[0].direction == TradeDirection.BUY
    assert trades[0].exec_strength == pytest.approx(145.5)

    assert len(orderbooks) == 1
    assert orderbooks[0].best_ask == 75_300
    assert orderbooks[0].best_bid == 75_200
    assert orderbooks[0].spread_ticks == 1

    assert len(fills) == 1
    assert fills[0].kiwoom_ord_no == "ORD-1"
    assert fills[0].symbol == "005930"
    assert fills[0].side == OrderSide.BUY
    assert fills[0].exec_qty == 10

    assert len(balances) == 1
    assert balances[0].symbol == "005930"
    assert balances[0].quantity == 10

    # Verify PING echo & REMOVE before REG order
    assert {"trnm": "PING"} in ws1.sent
    remove_idx = next(i for i, f in enumerate(ws1.sent) if f.get("trnm") == "REMOVE")
    reg_000660_idx = next(
        i
        for i, f in enumerate(ws1.sent)
        if f.get("trnm") == "REG" and "000660" in f["data"][0]["item"]
    )
    assert remove_idx < reg_000660_idx


@pytest.mark.asyncio
async def test_ws_exponential_backoff_reconnect_and_resubscription_recovery() -> None:
    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"token": "ws-tok", "expires_in": 3600})

    ws_first = _FakeWebSocket(
        [
            {"trnm": "LOGIN", "return_code": 0},
            ConnectionError("network dropped"),
        ]
    )
    ws_recovered = _FakeWebSocket(
        [
            {"trnm": "LOGIN", "return_code": 0},
            {
                "trnm": "REAL",
                "data": [
                    {"type": "0B", "item": "000660", "values": {"10": "180000", "15": "-50"}},
                ],
            },
        ]
    )

    connect_attempts = 0
    backoff_delays: list[float] = []

    @asynccontextmanager
    async def flaky_connect(url: str, **kwargs: Any):
        nonlocal connect_attempts
        connect_attempts += 1
        if connect_attempts == 1:
            yield ws_first
        elif connect_attempts == 2:
            raise OSError("temporary DNS failure")
        else:
            yield ws_recovered

    async def fake_sleep(delay: float) -> None:
        backoff_delays.append(delay)
        await asyncio.sleep(0)

    recovered_tick = asyncio.Event()
    received_ticks: list[TradeTick] = []

    async def on_trade(tick: TradeTick) -> None:
        received_ticks.append(tick)
        recovered_tick.set()

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(auth_handler),
    ) as http:
        client = KiwoomWSClient(
            ws_url="wss://mockapi.kiwoom.com:10000/api/dostk/websocket",
            auth=_make_auth(http),
            reconnect_base_seconds=1.0,
            reconnect_max_seconds=10.0,
            connect_fn=flaky_connect,
            sleep_fn=fake_sleep,
            jitter_fn=lambda lo, hi: 1.0,  # deterministic no-jitter for exact backoff assertion
        )
        client.on_trade(on_trade)
        await client.enable_account_streams(("00", "04"))
        await client.subscribe_symbols(["005930", "000660"])

        await client.start()
        await asyncio.wait_for(recovered_tick.wait(), timeout=2.0)
        assert client.reconnect_count == 1
        await client.stop()

    # Backoff sequence: attempt 0 -> 1.0s (after ws_first drop), attempt 1 -> 2.0s (after DNS failure)
    assert backoff_delays == [1.0, 2.0]

    # Verify recovered WS re-sent LOGIN + account streams (00, 04) + watchlist symbols (000660, 005930)
    assert ws_recovered.sent[0] == {"trnm": "LOGIN", "token": "ws-tok"}
    reg_frames = [f for f in ws_recovered.sent if f.get("trnm") == "REG"]
    assert any(
        set(f["data"][0]["type"]) == {"00", "04"} and f["data"][0]["item"] == [""]
        for f in reg_frames
    )
    assert any(
        set(f["data"][0]["type"]) == {"0B", "0D"}
        and set(f["data"][0]["item"]) == {"000660", "005930"}
        for f in reg_frames
    )
    assert len(received_ticks) == 1
    assert received_ticks[0].direction == TradeDirection.SELL


@pytest.mark.asyncio
async def test_ws_sends_reg_only_after_login_and_echoes_raw_ping_verbatim() -> None:
    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"token": "ws-tok", "expires_in": 3600})

    raw_ping_str = '{"custom_ts": 1700000001,   "trnm": "PING"}'

    class _RawPingWebSocket:
        def __init__(self) -> None:
            self.login_gate = asyncio.Event()
            self.sent_raw: list[str] = []
            self._queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def send(self, payload: str) -> None:
            self.sent_raw.append(payload)

        async def recv(self) -> str:
            await self.login_gate.wait()
            return json.dumps({"trnm": "LOGIN", "return_code": "0", "return_msg": "OK"})

        async def close(self) -> None:
            self._queue.put_nowait(None)

        def push_raw(self, raw: str) -> None:
            self._queue.put_nowait(raw)

        def __aiter__(self) -> _RawPingWebSocket:
            return self

        async def __anext__(self) -> str:
            item = await self._queue.get()
            if item is None:
                raise StopAsyncIteration
            return item

    ws_mock = _RawPingWebSocket()

    @asynccontextmanager
    async def connect(url: str, **kwargs: Any):
        yield ws_mock

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(auth_handler),
    ) as http:
        client = KiwoomWSClient(
            ws_url="wss://mockapi.kiwoom.com:10000/api/dostk/websocket",
            auth=_make_auth(http),
            connect_fn=connect,
        )
        await client.start()
        # Let _run_loop send LOGIN and pause on login_gate
        await asyncio.sleep(0.02)

        # Subscribing before LOGIN reply arrives MUST NOT send REG yet
        await client.subscribe_symbols(["A005930"], tr_types=("0B", "0D", "00", "04"))
        assert len(ws_mock.sent_raw) == 1
        assert json.loads(ws_mock.sent_raw[0])["trnm"] == "LOGIN"

        # Now release LOGIN reply with string "0" -> REG frames are sent after LOGIN
        ws_mock.login_gate.set()
        await client.wait_connected(timeout=2.0)

        # Push raw PING with unusual formatting and verify verbatim byte-for-byte echo
        ws_mock.push_raw(raw_ping_str)
        await asyncio.sleep(0.02)
        await client.stop()

    assert raw_ping_str in ws_mock.sent_raw
    parsed_frames = [json.loads(s) for s in ws_mock.sent_raw]
    assert parsed_frames[0]["trnm"] == "LOGIN"
    reg_frames = [f for f in parsed_frames[1:] if f.get("trnm") == "REG"]
    assert any(
        f["data"] == [{"item": [""], "type": ["00", "04"]}]
        for f in reg_frames
    )
    assert any(
        f["data"] == [{"item": ["005930"], "type": ["0B", "0D"]}]
        for f in reg_frames
    )

