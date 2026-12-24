"""Unit tests for single-session WS condition multiplexing (CNSRLST / CNSRREQ / CNSRCLR / REAL 02)."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.exceptions import KiwoomWebSocketError, UnsupportedExchangeError
from tape_pilot.kiwoom.schemas import (
    parse_ws_condition_initial_matches,
    parse_ws_condition_list,
    parse_ws_condition_realtime,
)
from tape_pilot.kiwoom.ws_client import KiwoomWSClient
from tape_pilot.models.market import ConditionAction, ConditionEvent, TradeTick


class _InteractiveFakeWS:
    """Interactive WS mock that responds automatically to LOGIN, CNSRLST, and CNSRREQ frames."""

    def __init__(
        self,
        *,
        condition_list_data: list[Any],
        initial_matches_by_seq: dict[str, list[Any]] | None = None,
    ) -> None:
        self._cond_list_data = condition_list_data
        self._initial_by_seq = initial_matches_by_seq or {}
        self._incoming: asyncio.Queue[str | Exception | None] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []

    async def send(self, payload: str) -> None:
        frame = json.loads(payload)
        self.sent.append(frame)
        trnm = frame.get("trnm")
        if trnm == "LOGIN":
            self._incoming.put_nowait(json.dumps({"trnm": "LOGIN", "return_code": "0"}))
        elif trnm == "CNSRLST":
            self._incoming.put_nowait(
                json.dumps(
                    {
                        "trnm": "CNSRLST",
                        "return_code": 0,
                        "data": self._cond_list_data,
                    }
                )
            )
        elif trnm == "CNSRREQ":
            seq = str(frame["seq"])
            self._incoming.put_nowait(
                json.dumps(
                    {
                        "trnm": "CNSRREQ",
                        "return_code": 0,
                        "seq": seq,
                        "data": self._initial_by_seq.get(seq, []),
                    }
                )
            )

    async def recv(self) -> str:
        item = await self._incoming.get()
        if isinstance(item, Exception):
            raise item
        if item is None:
            raise ConnectionError("closed")
        return item

    def push(self, item: dict[str, Any] | Exception | None) -> None:
        if isinstance(item, dict):
            self._incoming.put_nowait(json.dumps(item))
        else:
            self._incoming.put_nowait(item)

    async def close(self) -> None:
        self._incoming.put_nowait(None)

    def __aiter__(self) -> _InteractiveFakeWS:
        return self

    async def __anext__(self) -> str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item


def _make_auth(http: httpx.AsyncClient) -> KiwoomAuthManager:
    return KiwoomAuthManager(
        base_url="https://mockapi.kiwoom.com",
        app_key="k",
        app_secret="s",
        http_client=http,
    )


def test_condition_schema_parsers_handle_pair_and_dict_formats() -> None:
    pairs = parse_ws_condition_list(
        {"trnm": "CNSRLST", "data": [["0", "OTHER_COND"], ["2", "TAPE_EARLY_BREAK"]]}
    )
    assert pairs == {"OTHER_COND": "0", "TAPE_EARLY_BREAK": "2"}

    dicts = parse_ws_condition_list(
        {"trnm": "CNSRLST", "data": [{"seq": "5", "name": "TAPE_EARLY_BREAK"}]}
    )
    assert dicts == {"TAPE_EARLY_BREAK": "5"}

    initial = parse_ws_condition_initial_matches(
        {"trnm": "CNSRREQ", "seq": "2", "data": [{"jmcode": "A005930"}, "A000660"]},
        condition_name="TAPE_EARLY_BREAK",
    )
    assert [e.symbol for e in initial] == ["005930", "000660"]
    assert all(e.action == ConditionAction.SNAPSHOT and e.is_initial for e in initial)

    ins = parse_ws_condition_realtime(
        "A035420",
        {"841": "2", "9001": "A035420", "843": "I"},
        seq_to_name={"2": "TAPE_EARLY_BREAK"},
    )
    assert ins is not None
    assert ins.symbol == "035420"
    assert ins.condition_name == "TAPE_EARLY_BREAK"
    assert ins.action == ConditionAction.INSERT
    assert ins.is_initial is False

    dele = parse_ws_condition_realtime(
        "A035420",
        {"841": "2", "9001": "A035420", "843": "D"},
        seq_to_name={"2": "TAPE_EARLY_BREAK"},
    )
    assert dele is not None
    assert dele.action == ConditionAction.DELETE


@pytest.mark.asyncio
async def test_ws_multiplexes_condition_name_to_seq_and_market_ticks() -> None:
    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"token": "ws-tok", "expires_in": 3600})

    ws_mock = _InteractiveFakeWS(
        condition_list_data=[["0", "SOME_OTHER"], ["4", "TAPE_EARLY_BREAK"]],
        initial_matches_by_seq={"4": [{"jmcode": "A005930"}]},
    )

    @asynccontextmanager
    async def connect(url: str, **kwargs: Any):
        yield ws_mock

    cond_events: list[ConditionEvent] = []
    trade_ticks: list[TradeTick] = []
    rt_done = asyncio.Event()

    async def on_cond(ev: ConditionEvent) -> None:
        cond_events.append(ev)
        if ev.action == ConditionAction.DELETE:
            rt_done.set()

    async def on_trade(tick: TradeTick) -> None:
        trade_ticks.append(tick)

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(auth_handler),
    ) as http:
        client = KiwoomWSClient(
            ws_url="wss://mockapi.kiwoom.com:10000/api/dostk/websocket",
            auth=_make_auth(http),
            connect_fn=connect,
        )
        client.on_condition(on_cond)
        client.on_trade(on_trade)
        await client.start()
        await client.wait_connected(timeout=2.0)

        # Register by condition NAME -> resolves seq="4" from CNSRLST automatically
        initial = await client.register_condition_by_name("TAPE_EARLY_BREAK")
        assert len(initial) == 1
        assert initial[0].symbol == "005930"
        assert initial[0].seq == "4"
        assert initial[0].is_initial is True

        # Non-KRX exchange rejected
        with pytest.raises(UnsupportedExchangeError):
            await client.register_condition_by_name("SOME_OTHER", stex_tp="N")

        # Multiplexed 0B trade tick + 02 realtime I/D events on the SAME session
        ws_mock.push(
            {
                "trnm": "REAL",
                "data": [
                    {"type": "0B", "item": "A005930", "values": {"10": "+71200", "15": "+50"}},
                    {
                        "type": "02",
                        "item": "A000660",
                        "values": {"841": "4", "9001": "A000660", "843": "I"},
                    },
                    {
                        "type": "02",
                        "item": "A000660",
                        "values": {"841": "4", "9001": "A000660", "843": "D"},
                    },
                ],
            }
        )
        await asyncio.wait_for(rt_done.wait(), timeout=2.0)

        await client.unregister_condition_by_name("TAPE_EARLY_BREAK")
        await client.stop()

    assert len(trade_ticks) == 1
    assert trade_ticks[0].symbol == "005930"
    assert [(e.symbol, e.action, e.is_initial) for e in cond_events] == [
        ("005930", ConditionAction.SNAPSHOT, True),
        ("000660", ConditionAction.INSERT, False),
        ("000660", ConditionAction.DELETE, False),
    ]
    assert {
        "trnm": "CNSRREQ",
        "seq": "4",
        "search_type": "1",
        "stex_tp": "K",
    } in ws_mock.sent
    assert {"trnm": "CNSRCLR", "seq": "4"} in ws_mock.sent


@pytest.mark.asyncio
async def test_ws_enforces_max_10_active_conditions_guard() -> None:
    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"token": "ws-tok", "expires_in": 3600})

    cond_list = [[str(i), f"COND_{i}"] for i in range(12)]
    ws_mock = _InteractiveFakeWS(condition_list_data=cond_list)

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
        await client.wait_connected(timeout=2.0)

        for i in range(10):
            await client.register_condition_by_name(f"COND_{i}")

        # 11th distinct condition must be rejected by Kiwoom's 10-condition limit guard
        with pytest.raises(KiwoomWebSocketError, match="max 10"):
            await client.register_condition_by_name("COND_10")

        await client.stop()


@pytest.mark.asyncio
async def test_ws_reconnect_re_resolves_shifted_seq_and_restores_conditions_and_symbols() -> None:
    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"token": "ws-tok", "expires_in": 3600})

    # Session 1: TAPE_EARLY_BREAK has seq="1"
    ws1 = _InteractiveFakeWS(
        condition_list_data=[["1", "TAPE_EARLY_BREAK"]],
        initial_matches_by_seq={"1": [{"jmcode": "A005930"}]},
    )
    # Session 2 (after reconnect): condition seq shifted to "7"!
    ws2 = _InteractiveFakeWS(
        condition_list_data=[["0", "NEW_COND"], ["7", "TAPE_EARLY_BREAK"]],
        initial_matches_by_seq={"7": [{"jmcode": "A005930"}, {"jmcode": "A035420"}]},
    )

    sessions = [ws1, ws2]
    idx = 0
    reconnected_event = asyncio.Event()

    @asynccontextmanager
    async def connect(url: str, **kwargs: Any):
        nonlocal idx
        ws = sessions[idx]
        idx += 1
        yield ws

    seen_events: list[ConditionEvent] = []

    async def on_cond(ev: ConditionEvent) -> None:
        seen_events.append(ev)
        if ev.seq == "7" and ev.symbol == "035420":
            reconnected_event.set()

    async def fast_sleep(delay: float) -> None:
        await asyncio.sleep(0)

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(auth_handler),
    ) as http:
        client = KiwoomWSClient(
            ws_url="wss://mockapi.kiwoom.com:10000/api/dostk/websocket",
            auth=_make_auth(http),
            connect_fn=connect,
            sleep_fn=fast_sleep,
            jitter_fn=lambda a, b: 1.0,
        )
        client.on_condition(on_cond)
        await client.subscribe_symbols(["005930"])
        await client.register_condition_by_name("TAPE_EARLY_BREAK")

        await client.start()
        await client.wait_connected(timeout=2.0)

        # Verify session 1 registered seq="1"
        assert {"trnm": "CNSRREQ", "seq": "1", "search_type": "1", "stex_tp": "K"} in ws1.sent

        # Drop session 1 -> triggers reconnect onto session 2
        ws1.push(ConnectionError("simulated drop"))
        await asyncio.wait_for(reconnected_event.wait(), timeout=2.0)
        await client.stop()

    # Session 2 must re-register 0B/0D symbols AND re-resolve TAPE_EARLY_BREAK to new seq="7"!
    assert {"trnm": "CNSRLST"} in ws2.sent
    assert {"trnm": "CNSRREQ", "seq": "7", "search_type": "1", "stex_tp": "K"} in ws2.sent
    assert any(
        f.get("trnm") == "REG" and f["data"] == [{"item": ["005930"], "type": ["0B", "0D"]}]
        for f in ws2.sent
    )
    assert client.condition_map["TAPE_EARLY_BREAK"] == "7"
