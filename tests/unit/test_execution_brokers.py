"""Unit tests for KiwoomBroker (startup reconcile, partial fills, LIMIT timeout cancel) and ReplayPaperBroker (slippage & fees)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import httpx
import pytest

from tape_pilot.config import StrategyConfig
from tape_pilot.execution import KiwoomBroker, ReplayPaperBroker
from tape_pilot.kiwoom import KiwoomAuthManager, KiwoomRESTClient, PriorityTokenBucketLimiter
from tape_pilot.models import (
    BalanceEvent,
    CloseReason,
    FillEvent,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    PositionState,
)
from tape_pilot.risk import PositionMonitor


@pytest.mark.asyncio
async def test_kiwoom_broker_startup_reconcile_partial_fills_and_closing_sync() -> None:
    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    rest_calls: list[tuple[str, dict[str, object]]] = []
    ord_counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ord_counter
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "tok", "expires_in": 3600})
        api_id = request.headers["api-id"]
        body = json.loads(request.content.decode("utf-8"))
        rest_calls.append((api_id, body))

        if api_id == "kt00001":
            return httpx.Response(200, json={"return_code": 0, "entr": "10000000", "ord_alow_amt": "9500000"})
        if api_id == "kt00018":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "acnt_evlt_remn_indv_tot": [
                        {"stk_cd": "A035420", "rmnd_qty": "0005", "pur_pric": "+200000", "cur_prc": "+202000"}
                    ],
                },
            )
        if api_id in ("kt10000", "kt10001"):
            ord_counter += 1
            return httpx.Response(200, json={"return_code": 0, "ord_no": f"ORD-{ord_counter}", "dmst_stex_tp": "KRX"})
        return httpx.Response(200, json={"return_code": 0, "ord_no": "ORD-CANCEL"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
        rest = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=KiwoomAuthManager(base_url="https://mockapi.kiwoom.com", app_key="k", app_secret="s", http_client=http),
            rate_limiter=limiter,
            http_client=http,
        )
        broker = KiwoomBroker(strategy=strategy, rest_client=rest, position_monitor=monitor)

        fills_seen: list[tuple[OrderRecord, FillEvent]] = []
        closed_seen: list[Position] = []

        async def _on_fill(order: OrderRecord, fill: FillEvent) -> None:
            fills_seen.append((order, fill))

        async def _on_closed(pos: Position) -> None:
            closed_seen.append(pos)

        broker.on_fill(_on_fill)
        broker.on_position_closed(_on_closed)

        # 1. Startup reconcile syncs kt00001 cash & kt00018 pre-existing holding (A035420 -> 035420)
        summary, positions = await broker.reconcile_on_startup()
        assert summary.orderable_cash_krw == 9_500_000
        assert "035420" in positions
        assert positions["035420"].quantity == 5
        assert positions["035420"].highest_price == pytest.approx(202_000.0)

        # 2. Submit MARKET BUY for 10 shares of 005930 -> ord_uv="" & KRX fixed
        buy_order = await broker.submit_order(
            OrderIntent(
                symbol="A005930",
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=10,
                expected_price=70_000,
                take_profit_pct=1.5,
                stop_loss_pct=0.8,
                detection_source="condition:TAPE_EARLY_BREAK",
            )
        )
        assert buy_order.kiwoom_ord_no == "ORD-1"
        assert "005930" in broker.pending_buy_symbols
        kt10000_body = next(body for api_id, body in rest_calls if api_id == "kt10000")
        assert kt10000_body["dmst_stex_tp"] == "KRX"
        assert kt10000_body["trde_tp"] == "3"
        assert kt10000_body["ord_uv"] == ""

        # 3. WS 00 partial buy fill #1 (4 @ 70,000) then fill #2 (6 @ 70,200) -> weighted avg 70,120.0
        await broker.handle_fill_event(
            FillEvent(
                kiwoom_ord_no="ORD-1",
                symbol="A005930",
                side=OrderSide.BUY,
                order_qty=10,
                unfilled_qty=6,
                exec_price=70_000,
                exec_qty=4,
            )
        )
        assert buy_order.status == OrderStatus.PARTIALLY_FILLED
        assert buy_order.filled_qty == 4
        assert monitor.get("005930").quantity == 4  # type: ignore[union-attr]

        await broker.handle_fill_event(
            FillEvent(
                kiwoom_ord_no="ORD-1",
                symbol="A005930",
                side=OrderSide.BUY,
                order_qty=10,
                unfilled_qty=0,
                exec_price=70_200,
                exec_qty=6,
            )
        )
        assert buy_order.status == OrderStatus.FILLED
        assert buy_order.filled_qty == 10
        assert buy_order.avg_fill_price == pytest.approx(70_120.0)
        assert "005930" not in broker.pending_buy_symbols
        pos_sec = monitor.get("005930")
        assert pos_sec is not None
        assert pos_sec.quantity == 10
        assert pos_sec.entry_avg_price == pytest.approx(70_120.0)

        # 4. Partial sell fills (4 @ 71,000 then 6 @ 71,200 -> avg exit 71,120.0) close position on completion
        sell_intent = monitor.request_close("005930", expected_price=71_100, close_reason=CloseReason.HARD_TP)
        assert sell_intent is not None
        sell_order = await broker.submit_order(sell_intent)
        assert sell_order.kiwoom_ord_no == "ORD-2"

        await broker.handle_fill_event(
            FillEvent(
                kiwoom_ord_no="ORD-2",
                symbol="A005930",
                side=OrderSide.SELL,
                order_qty=10,
                unfilled_qty=6,
                exec_price=71_000,
                exec_qty=4,
            )
        )
        assert sell_order.status == OrderStatus.PARTIALLY_FILLED
        assert len(closed_seen) == 0  # still closing remaining 6 shares

        await broker.handle_fill_event(
            FillEvent(
                kiwoom_ord_no="ORD-2",
                symbol="A005930",
                side=OrderSide.SELL,
                order_qty=10,
                unfilled_qty=0,
                exec_price=71_200,
                exec_qty=6,
            )
        )
        assert sell_order.status == OrderStatus.FILLED
        assert sell_order.avg_fill_price == pytest.approx(71_120.0)
        assert monitor.get("005930") is None
        assert len(closed_seen) == 1
        assert closed_seen[0].exit_price == pytest.approx(71_120.0)
        assert closed_seen[0].exit_reason == CloseReason.HARD_TP
        assert closed_seen[0].realized_pnl_krw is not None and closed_seen[0].realized_pnl_krw > 0

        # 5. WS 04 balance update with A-prefix normalizes symbol
        await broker.handle_balance_event(
            BalanceEvent(symbol="A035420", quantity=5, avg_entry_price=200_000.0, current_price=205_000)
        )
        assert monitor.get("035420").highest_price == pytest.approx(205_000.0)  # type: ignore[union-attr]

        await broker.close()
        await limiter.close()


@pytest.mark.asyncio
async def test_kiwoom_broker_unfilled_limit_order_auto_cancels_via_kt10003() -> None:
    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    monitor.open_position(symbol="005930", quantity=10, entry_avg_price=70_000.0)

    cancelled_calls: list[dict[str, object]] = []
    timeout_gate = asyncio.Event()

    async def gated_sleep(duration: float) -> None:
        assert duration == pytest.approx(10.0)
        await timeout_gate.wait()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "tok", "expires_in": 3600})
        api_id = request.headers["api-id"]
        body = json.loads(request.content.decode("utf-8"))
        if api_id == "kt10003":
            cancelled_calls.append(body)
            return httpx.Response(200, json={"return_code": 0, "ord_no": "CNCL-1"})
        return httpx.Response(200, json={"return_code": 0, "ord_no": "LIM-1", "dmst_stex_tp": "KRX"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
        rest = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=KiwoomAuthManager(base_url="https://mockapi.kiwoom.com", app_key="k", app_secret="s", http_client=http),
            rate_limiter=limiter,
            min_request_interval_sec=0.0,
            http_client=http,
        )
        broker = KiwoomBroker(
            strategy=strategy,
            rest_client=rest,
            position_monitor=monitor,
            sleep_fn=gated_sleep,
        )

        # Submit LIMIT sell (transitions position OPEN -> CLOSING)
        sell_intent = monitor.request_close(
            "005930",
            expected_price=71_000,
            close_reason=CloseReason.LLM_SELL,
            order_type=OrderType.LIMIT,
            limit_price=71_500,
        )
        assert sell_intent is not None
        order = await broker.submit_order(sell_intent)
        assert order.status == OrderStatus.SUBMITTED
        assert monitor.get("005930").state == PositionState.CLOSING  # type: ignore[union-attr]

        # Fire timeout -> auto-cancels via kt10003 and reverts position CLOSING -> OPEN!
        timeout_gate.set()
        await asyncio.sleep(0.02)

        assert len(cancelled_calls) == 1
        assert cancelled_calls[0]["orig_ord_no"] == "LIM-1"
        assert cancelled_calls[0]["cncl_qty"] == "0"
        assert order.status == OrderStatus.CANCELLED
        assert monitor.get("005930").state == PositionState.OPEN  # type: ignore[union-attr]

        await broker.close()
        await limiter.close()


@pytest.mark.asyncio
async def test_replay_paper_broker_orderbook_fills_slippage_and_resting_limit() -> None:
    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    broker = ReplayPaperBroker(
        strategy=strategy,
        position_monitor=monitor,
        initial_cash_krw=10_000_000,
    )
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)

    # Seed 0D orderbook: bid1=70,000, ask1=70,100
    await broker.update_orderbook(
        OrderbookSnapshot(
            symbol="005930",
            bids=[OrderbookLevel(price=70_000, quantity=500)],
            asks=[OrderbookLevel(price=70_100, quantity=500)],
            timestamp=t0,
        )
    )

    # 1. MARKET BUY expected at 70,000 fills at ask1=70,100 -> adverse slippage = +14.29 bps
    buy_rec = await broker.submit_order(
        OrderIntent(
            symbol="005930",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=10,
            expected_price=70_000,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
            detection_source="condition:TAPE_EARLY_BREAK",
        ),
        now=t0,
    )
    assert buy_rec.status == OrderStatus.FILLED
    assert buy_rec.avg_fill_price == pytest.approx(70_100.0)
    buy_fill = broker.fill_history[0]
    assert buy_fill.slippage_bps == pytest.approx(((70_100 - 70_000) / 70_000) * 10_000, abs=0.02)
    assert buy_fill.fee_krw == pytest.approx(round(701_000 * 0.00015, 2))
    assert buy_fill.tax_krw == 0.0

    # 2. Update orderbook higher: bid1=71,000, ask1=71,100 -> MARKET SELL expected 71,100 fills at bid1=71,000
    await broker.update_orderbook(
        OrderbookSnapshot(
            symbol="005930",
            bids=[OrderbookLevel(price=71_000, quantity=500)],
            asks=[OrderbookLevel(price=71_100, quantity=500)],
            timestamp=t0,
        )
    )
    sell_intent = monitor.request_close("005930", expected_price=71_100, close_reason=CloseReason.HARD_TP)
    assert sell_intent is not None
    sell_rec = await broker.submit_order(sell_intent, now=t0)
    assert sell_rec.status == OrderStatus.FILLED
    sell_fill = broker.fill_history[1]
    assert sell_fill.exec_price == 71_000
    assert sell_fill.slippage_bps == pytest.approx(((71_100 - 71_000) / 71_100) * 10_000, abs=0.02)
    assert sell_fill.tax_krw == pytest.approx(round(710_000 * 0.0018, 2))
    assert broker.daily_realized_pnl_krw > 0

    # 3. Resting LIMIT BUY below ask1=71,100 stays SUBMITTED until ask1 drops <= 70,500
    lim_order = await broker.submit_order(
        OrderIntent(
            symbol="005930",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=5,
            limit_price=70_500,
            expected_price=70_500,
        ),
        now=t0,
    )
    assert lim_order.status == OrderStatus.SUBMITTED
    assert "005930" in broker.pending_buy_symbols

    matched = await broker.update_orderbook(
        OrderbookSnapshot(
            symbol="005930",
            bids=[OrderbookLevel(price=70_300, quantity=500)],
            asks=[OrderbookLevel(price=70_400, quantity=500)],
            timestamp=t0,
        )
    )
    assert len(matched) == 1
    assert lim_order.status == OrderStatus.FILLED
    assert matched[0].exec_price == 70_400
    assert "005930" not in broker.pending_buy_symbols


@pytest.mark.asyncio
async def test_kiwoom_broker_blocks_duplicate_sell_and_protects_closing_from_04_balance() -> None:
    from tape_pilot.kiwoom.exceptions import KiwoomOrderError

    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    monitor.open_position(symbol="005380", quantity=100, entry_avg_price=200_000.0)
    sell_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sell_requests
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "tok", "expires_in": 3600})
        if request.headers["api-id"] == "kt10001":
            sell_requests += 1
            return httpx.Response(
                200,
                json={"return_code": 0, "ord_no": f"SELL-{sell_requests}", "dmst_stex_tp": "KRX"},
            )
        return httpx.Response(200, json={"return_code": 0})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
        rest = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=KiwoomAuthManager(base_url="https://mockapi.kiwoom.com", app_key="k", app_secret="s", http_client=http),
            rate_limiter=limiter,
            http_client=http,
        )
        broker = KiwoomBroker(strategy=strategy, rest_client=rest, position_monitor=monitor)

        sell_intent = monitor.request_close("005380", expected_price=200_500, close_reason=CloseReason.LLM_SELL)
        assert sell_intent is not None
        first_order = await broker.submit_order(sell_intent)
        assert first_order.kiwoom_ord_no == "SELL-1"
        assert "005380" in broker.pending_sell_symbols
        assert monitor.get("005380").state == PositionState.CLOSING  # type: ignore[union-attr]

        # 1. Duplicate SELL while SELL-1 is active MUST be rejected without calling kt10001 or reverting CLOSING!
        with pytest.raises(KiwoomOrderError, match="Duplicate SELL rejected"):
            await broker.submit_order(
                OrderIntent(
                    symbol="005380",
                    side=OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    quantity=100,
                    expected_price=200_500,
                    close_reason=CloseReason.LLM_SELL,
                )
            )
        assert sell_requests == 1
        assert monitor.get("005380").state == PositionState.CLOSING  # type: ignore[union-attr]

        # 2. Stale/intermediate WS 04 balance frame during CLOSING must NOT overwrite or delete the position
        await broker.handle_balance_event(
            BalanceEvent(symbol="A005380", quantity=0, avg_entry_price=200_000.0, current_price=200_500)
        )
        pos_after_04 = monitor.get("005380")
        assert pos_after_04 is not None
        assert pos_after_04.state == PositionState.CLOSING
        assert pos_after_04.quantity == 100

        await broker.close()
        await limiter.close()


@pytest.mark.asyncio
async def test_kiwoom_broker_split_sell_fills_aggregate_into_single_closed_trade(tmp_path) -> None:
    from tape_pilot.storage import Database, TradeRepository

    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    db = Database(tmp_path / "split_fills.db")
    await db.connect()
    repo = TradeRepository(db)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "tok", "expires_in": 3600})
        return httpx.Response(200, json={"return_code": 0, "ord_no": "SELL-SPLIT", "dmst_stex_tp": "KRX"})

    try:
        async with httpx.AsyncClient(
            base_url="https://mockapi.kiwoom.com",
            transport=httpx.MockTransport(handler),
        ) as http:
            limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
            rest = KiwoomRESTClient(
                base_url="https://mockapi.kiwoom.com",
                auth=KiwoomAuthManager(base_url="https://mockapi.kiwoom.com", app_key="k", app_secret="s", http_client=http),
                rate_limiter=limiter,
                http_client=http,
            )
            broker = KiwoomBroker(strategy=strategy, rest_client=rest, position_monitor=monitor)

            closed_events: list[Position] = []
            fill_events: list[FillEvent] = []

            async def _on_fill(order: OrderRecord, fill: FillEvent) -> None:
                await repo.record_fill_and_update_order(order, fill)
                fill_events.append(fill)

            async def _on_closed(pos: Position) -> None:
                await repo.close_position(pos)
                closed_events.append(pos)

            broker.on_fill(_on_fill)
            broker.on_position_closed(_on_closed)

            # Open 100 shares @ 200,000 and persist position row
            pos = monitor.open_position(
                symbol="005380",
                quantity=100,
                entry_avg_price=200_000.0,
                buy_fee_krw=3_000.0,
                detection_source="condition:TAPE_EARLY_BREAK",
            )
            pos.position_id = await repo.open_position(pos)

            sell_intent = monitor.request_close("005380", expected_price=201_000, close_reason=CloseReason.LLM_SELL)
            assert sell_intent is not None
            sell_order = await broker.submit_order(sell_intent)
            await repo.upsert_order(sell_order)

            # 3 split fills: 30 @ 201,000 (unfilled 70), 40 @ 200,800 (unfilled 30), 30 @ 200,500 (unfilled 0)
            # Note: 2nd & 3rd frames simulate cumulative FID 911 (70, 100) to verify incremental normalization too!
            await broker.handle_fill_event(
                FillEvent(
                    kiwoom_ord_no="SELL-SPLIT",
                    symbol="A005380",
                    side=OrderSide.SELL,
                    order_qty=100,
                    unfilled_qty=70,
                    exec_price=201_000,
                    exec_qty=30,
                )
            )
            assert len(closed_events) == 0
            assert monitor.get("005380") is not None
            assert monitor.get("005380").quantity == 70  # type: ignore[union-attr]
            assert monitor.get("005380").state == PositionState.CLOSING  # type: ignore[union-attr]

            # Duplicate of 1st frame must be ignored completely
            await broker.handle_fill_event(
                FillEvent(
                    kiwoom_ord_no="SELL-SPLIT",
                    symbol="A005380",
                    side=OrderSide.SELL,
                    order_qty=100,
                    unfilled_qty=70,
                    exec_price=201_000,
                    exec_qty=30,
                )
            )
            assert len(fill_events) == 1
            assert len(closed_events) == 0

            # 2nd split fill (cumulative 70 -> incremental 40 @ 200,800)
            await broker.handle_fill_event(
                FillEvent(
                    kiwoom_ord_no="SELL-SPLIT",
                    symbol="A005380",
                    side=OrderSide.SELL,
                    order_qty=100,
                    unfilled_qty=30,
                    exec_price=200_800,
                    exec_qty=70,
                )
            )
            assert len(closed_events) == 0
            assert monitor.get("005380").quantity == 30  # type: ignore[union-attr]

            # 3rd final split fill (cumulative 100 -> incremental 30 @ 200,500)
            await broker.handle_fill_event(
                FillEvent(
                    kiwoom_ord_no="SELL-SPLIT",
                    symbol="A005380",
                    side=OrderSide.SELL,
                    order_qty=100,
                    unfilled_qty=0,
                    exec_price=200_500,
                    exec_qty=100,
                )
            )
            # Duplicate final frame after FILLED must be ignored
            await broker.handle_fill_event(
                FillEvent(
                    kiwoom_ord_no="SELL-SPLIT",
                    symbol="A005380",
                    side=OrderSide.SELL,
                    order_qty=100,
                    unfilled_qty=0,
                    exec_price=200_500,
                    exec_qty=100,
                )
            )

            assert len(fill_events) == 3
            assert [f.exec_qty for f in fill_events] == [30, 40, 30]
            assert len(closed_events) == 1
            assert monitor.get("005380") is None
            assert "005380" not in broker.pending_sell_symbols

            # Weighted-average exit price: (30*201000 + 40*200800 + 30*200500) / 100 = 200,770.0
            closed = closed_events[0]
            assert closed.quantity == 100
            assert closed.exit_price == pytest.approx(200_770.0)
            assert closed.exit_reason == CloseReason.LLM_SELL

            # SQLite summary MUST count exactly 1 completed trade (not 3!)
            summary = await repo.get_daily_summary()
            assert summary.trade_count == 1
            rows = await repo.get_daily_journal_rows()
            assert len(rows) == 1
            assert int(rows[0]["qty"]) == 100
            assert float(rows[0]["exit_price"]) == pytest.approx(200_770.0)

            await broker.close()
            await limiter.close()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_kiwoom_broker_buy_cumulative_911_sequence_keeps_filled_le_qty_and_blocks_early_sell(
    tmp_path,
) -> None:
    """Reproduce real-DB 30-share BUY cumulative 911 sequence (10,11,16,18,21,22,24,29,30):

    - Must normalize to filled_qty == 30 (NEVER 181!) with invariant filled_qty <= req_qty.
    - While BUY is PARTIALLY_FILLED, early SELL & mid-BUY WS 04 balance frames must be blocked.
    - SQLite must contain a single OPEN position row updated cleanly to qty=30 (no duplicates).
    """
    from tape_pilot.kiwoom.exceptions import KiwoomOrderError
    from tape_pilot.kiwoom.schemas import parse_ws_fill
    from tape_pilot.storage import Database, TradeRepository

    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    db = Database(tmp_path / "buy_cum_911.db")
    await db.connect()
    repo = TradeRepository(db)
    sell_rest_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sell_rest_calls
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "tok", "expires_in": 3600})
        api_id = request.headers["api-id"]
        if api_id == "kt10000":
            return httpx.Response(200, json={"return_code": 0, "ord_no": "BUY-30", "dmst_stex_tp": "KRX"})
        if api_id == "kt10001":
            sell_rest_calls += 1
            return httpx.Response(200, json={"return_code": 0, "ord_no": f"SELL-{sell_rest_calls}", "dmst_stex_tp": "KRX"})
        return httpx.Response(200, json={"return_code": 0})

    try:
        async with httpx.AsyncClient(
            base_url="https://mockapi.kiwoom.com",
            transport=httpx.MockTransport(handler),
        ) as http:
            limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
            rest = KiwoomRESTClient(
                base_url="https://mockapi.kiwoom.com",
                auth=KiwoomAuthManager(base_url="https://mockapi.kiwoom.com", app_key="k", app_secret="s", http_client=http),
                rate_limiter=limiter,
                http_client=http,
            )
            broker = KiwoomBroker(strategy=strategy, rest_client=rest, position_monitor=monitor)

            fills_recorded: list[FillEvent] = []

            async def _on_fill(order: OrderRecord, fill: FillEvent) -> None:
                await repo.record_fill_and_update_order(order, fill)
                fills_recorded.append(fill)
                if order.side == OrderSide.BUY:
                    pos = monitor.get(order.symbol)
                    if pos is not None:
                        if pos.position_id is None:
                            pos.position_id = await repo.open_position(pos)
                        else:
                            await repo.update_position_fill(pos)

            broker.on_fill(_on_fill)

            buy_order = await broker.submit_order(
                OrderIntent(
                    symbol="A005380",
                    side=OrderSide.BUY,
                    order_type=OrderType.MARKET,
                    quantity=30,
                    expected_price=200_000,
                    take_profit_pct=1.5,
                    stop_loss_pct=0.8,
                    detection_source="condition:TAPE_EARLY_BREAK",
                )
            )
            assert "005380" in broker.pending_buy_symbols

            # Real-DB cumulative FID 911 sequence for a 30-share BUY (without FID 915):
            cum_sequence = [10, 11, 16, 18, 21, 22, 24, 29, 30]
            expected_increments = [10, 1, 5, 2, 3, 1, 2, 5, 1]

            for cum_qty in cum_sequence:
                frame = parse_ws_fill(
                    "A005380",
                    {
                        "9203": "BUY-30",
                        "9001": "A005380",
                        "907": "2",  # BUY
                        "900": "30",
                        "902": str(30 - cum_qty),
                        "910": "+200000",
                        "911": str(cum_qty),
                    },
                )
                assert frame is not None
                await broker.handle_fill_event(frame)
                assert buy_order.filled_qty == cum_qty
                assert buy_order.filled_qty <= buy_order.req_qty

                if cum_qty < 30:
                    assert buy_order.status == OrderStatus.PARTIALLY_FILLED
                    assert "005380" in broker.pending_buy_symbols
                    # Early SELL while BUY is incomplete MUST be rejected!
                    with pytest.raises(KiwoomOrderError, match="Early SELL rejected"):
                        await broker.submit_order(
                            OrderIntent(
                                symbol="005380",
                                side=OrderSide.SELL,
                                order_type=OrderType.MARKET,
                                quantity=cum_qty,
                                expected_price=200_000,
                                close_reason=CloseReason.HARD_SL,
                            )
                        )
                    # Mid-BUY WS 04 balance frame must NOT overwrite or create duplicate position
                    await broker.handle_balance_event(
                        BalanceEvent(
                            symbol="A005380",
                            quantity=99,
                            avg_entry_price=199_000.0,
                            current_price=200_000,
                        )
                    )
                    assert monitor.get("005380").quantity == cum_qty  # type: ignore[union-attr]

            # Duplicate final 00 frame after FILLED must be ignored
            dup_final = parse_ws_fill(
                "A005380",
                {
                    "9203": "BUY-30",
                    "9001": "A005380",
                    "907": "2",
                    "900": "30",
                    "902": "0",
                    "910": "+200000",
                    "911": "30",
                },
            )
            assert dup_final is not None
            await broker.handle_fill_event(dup_final)

            assert sell_rest_calls == 0
            assert buy_order.status == OrderStatus.FILLED
            assert buy_order.filled_qty == 30
            assert "005380" not in broker.pending_buy_symbols
            assert [f.exec_qty for f in fills_recorded] == expected_increments
            assert sum(f.exec_qty for f in fills_recorded) == 30

            pos = monitor.get("005380")
            assert pos is not None
            assert pos.quantity == 30
            assert pos.detection_source == "condition:TAPE_EARLY_BREAK"

            # Verify SQLite orders, fills, and positions invariants
            ord_row = await (
                await db.connection.execute(
                    "SELECT qty, filled_qty, status FROM orders WHERE internal_order_id = ?",
                    (buy_order.order_id,),
                )
            ).fetchone()
            assert ord_row is not None
            assert int(ord_row["qty"]) == 30
            assert int(ord_row["filled_qty"]) == 30
            assert ord_row["status"] == "FILLED"

            fill_sum_row = await (
                await db.connection.execute(
                    "SELECT COALESCE(SUM(fill_qty), 0) AS total_fill_qty FROM fills WHERE order_id = ?",
                    (buy_order.order_id,),
                )
            ).fetchone()
            assert fill_sum_row is not None
            assert int(fill_sum_row["total_fill_qty"]) == 30

            pos_rows = await (
                await db.connection.execute(
                    "SELECT id, qty, detection_source, status FROM positions WHERE symbol = '005380'"
                )
            ).fetchall()
            assert len(pos_rows) == 1
            assert int(pos_rows[0]["qty"]) == 30
            assert pos_rows[0]["detection_source"] == "condition:TAPE_EARLY_BREAK"
            assert pos_rows[0]["status"] == "OPEN"

            await broker.close()
            await limiter.close()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_kiwoom_broker_buy_prefers_unit_fid_915_914_and_dedups_against_911() -> None:
    """When both FID 915/914 (unit) and FID 911/910 (cumulative) arrive on BUY, unit fields win without overshoot."""
    from tape_pilot.kiwoom.schemas import parse_ws_fill

    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "tok", "expires_in": 3600})
        return httpx.Response(200, json={"return_code": 0, "ord_no": "BUY-UNIT", "dmst_stex_tp": "KRX"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
        rest = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=KiwoomAuthManager(base_url="https://mockapi.kiwoom.com", app_key="k", app_secret="s", http_client=http),
            rate_limiter=limiter,
            http_client=http,
        )
        broker = KiwoomBroker(strategy=strategy, rest_client=rest, position_monitor=monitor)
        buy_order = await broker.submit_order(
            OrderIntent(
                symbol="005380",
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=30,
                expected_price=200_000,
            )
        )

        # Split unit fills: 10@200,000, 1@200,500, 5@200,500, 14@201,000 -> total 30
        frames = [
            {"915": "10", "914": "+200000", "911": "10", "910": "+200000", "902": "20"},
            {"915": "1", "914": "+200500", "911": "11", "910": "+200045", "902": "19"},
            # Duplicate of frame #2 must be ignored via cum_exec_qty=11 <= filled_qty=11
            {"915": "1", "914": "+200500", "911": "11", "910": "+200045", "902": "19"},
            {"915": "5", "914": "+200500", "911": "16", "910": "+200188", "902": "14"},
            {"915": "14", "914": "+201000", "911": "30", "910": "+200567", "902": "0"},
        ]
        for f in frames:
            ev = parse_ws_fill(
                "A005380",
                {"9203": "BUY-UNIT", "9001": "A005380", "907": "2", "900": "30", **f},
            )
            assert ev is not None
            await broker.handle_fill_event(ev)

        assert buy_order.status == OrderStatus.FILLED
        assert buy_order.filled_qty == 30
        expected_avg = (10 * 200_000 + 6 * 200_500 + 14 * 201_000) / 30
        assert buy_order.avg_fill_price == pytest.approx(expected_avg, abs=0.1)
        pos = monitor.get("005380")
        assert pos is not None and pos.quantity == 30

        await broker.close()
        await limiter.close()


@pytest.mark.asyncio
async def test_kiwoom_broker_ignores_delayed_04_balance_15ms_after_closed_no_ghost_position(
    tmp_path,
) -> None:
    """Delayed WS 04 balance frame arriving 15ms (and 4.9s) after CLOSED must NOT spawn a ghost position."""
    from datetime import timedelta

    from tape_pilot.storage import Database, TradeRepository

    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    db = Database(tmp_path / "ghost_04.db")
    await db.connect()
    repo = TradeRepository(db)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": 0, "token": "tok", "expires_in": 3600})
        return httpx.Response(200, json={"return_code": 0, "ord_no": "SELL-CLOSE", "dmst_stex_tp": "KRX"})

    try:
        async with httpx.AsyncClient(
            base_url="https://mockapi.kiwoom.com",
            transport=httpx.MockTransport(handler),
        ) as http:
            limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
            rest = KiwoomRESTClient(
                base_url="https://mockapi.kiwoom.com",
                auth=KiwoomAuthManager(base_url="https://mockapi.kiwoom.com", app_key="k", app_secret="s", http_client=http),
                rate_limiter=limiter,
                http_client=http,
            )
            broker = KiwoomBroker(
                strategy=strategy,
                rest_client=rest,
                position_monitor=monitor,
                balance_post_close_grace_seconds=5.0,
            )

            async def _on_closed(pos: Position) -> None:
                await repo.close_position(pos)

            broker.on_position_closed(_on_closed)

            t_open = datetime(2026, 12, 23, 0, 14, 0, tzinfo=UTC)
            t_close = datetime(2026, 12, 23, 0, 15, 0, tzinfo=UTC)

            # Open & persist single position row (and verify calling repo.open_position again deduplicates)
            pos = monitor.open_position(
                symbol="005380",
                quantity=30,
                entry_avg_price=200_000.0,
                detection_source="condition:TAPE_EARLY_BREAK",
                opened_at=t_open,
            )
            pos.position_id = await repo.open_position(pos)
            dedup_id = await repo.open_position(pos)
            assert dedup_id == pos.position_id

            # Close via SELL fill at t_close
            sell_intent = monitor.request_close("005380", expected_price=201_000, close_reason=CloseReason.HARD_TP)
            assert sell_intent is not None
            await broker.submit_order(sell_intent)
            await broker.handle_fill_event(
                FillEvent(
                    kiwoom_ord_no="SELL-CLOSE",
                    symbol="A005380",
                    side=OrderSide.SELL,
                    order_qty=30,
                    unfilled_qty=0,
                    exec_price=201_000,
                    exec_qty=30,
                    timestamp=t_close,
                )
            )
            assert monitor.get("005380") is None

            # 15ms AFTER CLOSED: delayed WS 04 balance frame arrives with stale qty=30 -> MUST BE IGNORED!
            await broker.handle_balance_event(
                BalanceEvent(
                    symbol="A005380",
                    quantity=30,
                    avg_entry_price=200_000.0,
                    current_price=201_000,
                    timestamp=t_close + timedelta(milliseconds=15),
                )
            )
            assert monitor.get("005380") is None

            # 4.9s AFTER CLOSED (still within 5.0s grace) -> STILL IGNORED!
            await broker.handle_balance_event(
                BalanceEvent(
                    symbol="A005380",
                    quantity=30,
                    avg_entry_price=200_000.0,
                    current_price=201_000,
                    timestamp=t_close + timedelta(seconds=4.9),
                )
            )
            assert monitor.get("005380") is None

            # SQLite must have ONLY the 1 original CLOSED position row (0 ws_04_balance ghost rows)
            pos_rows = await (
                await db.connection.execute(
                    "SELECT id, detection_source, status FROM positions WHERE symbol = '005380'"
                )
            ).fetchall()
            assert len(pos_rows) == 1
            assert pos_rows[0]["detection_source"] == "condition:TAPE_EARLY_BREAK"
            assert pos_rows[0]["status"] == "CLOSED"

            await broker.close()
            await limiter.close()
    finally:
        await db.close()

