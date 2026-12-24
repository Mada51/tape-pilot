"""Unit tests for Kiwoom defensive schema parsing, symbol normalization, and order payloads."""

from __future__ import annotations

import pytest

from tape_pilot.config import ScreenerConfig
from tape_pilot.kiwoom.schemas import (
    build_amend_order_payload,
    build_cancel_order_payload,
    build_place_order_payload,
    build_ws_register_frame,
    is_success_return_code,
    parse_million_krw,
    parse_padded_float,
    parse_padded_int,
    parse_signed_price,
    parse_signed_volume_with_side,
    parse_ws_balance,
    parse_ws_fill,
    parse_ws_orderbook,
    parse_ws_trade_tick,
)
from tape_pilot.models import (
    BalanceEvent,
    FillEvent,
    OrderbookSnapshot,
    OrderIntent,
    OrderSide,
    OrderType,
    Position,
    TradeDirection,
    TradeTick,
    normalize_symbol,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A005930", "005930"),
        ("a005930", "005930"),
        ("  A000660  ", "000660"),
        ("005930", "005930"),
        ("A00593K", "00593K"),
        ("", ""),
    ],
)
def test_normalize_symbol(raw: str, expected: str) -> None:
    assert normalize_symbol(raw) == expected


def test_models_and_config_normalize_a_prefixed_symbols() -> None:
    tick = TradeTick(symbol="A005930", price=71_200, volume=10, direction=TradeDirection.BUY)
    assert tick.symbol == "005930"
    assert tick.side == TradeDirection.BUY

    ob = OrderbookSnapshot(symbol="a000660")
    assert ob.symbol == "000660"

    intent = OrderIntent(
        symbol=" A035420 ",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=1,
        expected_price=200_000,
    )
    assert intent.symbol == "035420"

    fill = FillEvent(kiwoom_ord_no="1", symbol="A005930", side=OrderSide.BUY)
    assert fill.symbol == "005930"

    bal = BalanceEvent(symbol="A005930", quantity=1, avg_entry_price=71_200.0)
    assert bal.symbol == "005930"

    pos = Position(
        symbol="A005930",
        quantity=1,
        entry_avg_price=71_200.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        high_water_mark=71_200.0,
    )
    assert pos.symbol == "005930"

    screener = ScreenerConfig(fallback_watchlist=["A005930", " a000660 "])
    assert screener.fallback_watchlist == ["005930", "000660"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+71200", 71_200),
        ("-71200", 71_200),
        ("-00071200", 71_200),
        (" +71,200 ", 71_200),
        (71_200, 71_200),
        (-71_200, 71_200),
        ("", 0),
        (None, 0),
    ],
)
def test_parse_signed_price(raw: object, expected: int) -> None:
    assert parse_signed_price(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected_side", "expected_qty"),
    [
        ("+150", TradeDirection.BUY, 150),
        ("-00080", TradeDirection.SELL, 80),
        (" +1,200 ", TradeDirection.BUY, 1_200),
        ("50", TradeDirection.UNKNOWN, 50),
        (-25, TradeDirection.SELL, 25),
        ("", TradeDirection.UNKNOWN, 0),
    ],
)
def test_parse_signed_volume_with_side(
    raw: object,
    expected_side: TradeDirection,
    expected_qty: int,
) -> None:
    side, qty = parse_signed_volume_with_side(raw)
    assert side == expected_side
    assert qty == expected_qty


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (0, True),
        ("0", True),
        (" 0 ", True),
        (1, False),
        ("1", False),
        (8005, False),
        ("8005", False),
        ("", False),
        (None, False),
        (False, False),
        (True, False),
    ],
)
def test_is_success_return_code(code: object, expected: bool) -> None:
    assert is_success_return_code(code) is expected


def test_parse_padded_helpers() -> None:
    assert parse_padded_int("000010000000") == 10_000_000
    assert parse_padded_int("-000500", absolute=True) == 500
    assert parse_padded_float("+02.35") == pytest.approx(2.35)
    assert parse_padded_float("-01.20") == pytest.approx(-1.20)
    assert parse_padded_float("-0071200.5", absolute=True) == pytest.approx(71_200.5)
    assert parse_million_krw("814394") == 814_394_000_000
    assert parse_million_krw("+12,345") == 12_345_000_000
    assert parse_million_krw("") == 0


def test_ws_0b_and_0d_parse_signed_prices_and_volumes() -> None:
    buy_tick = parse_ws_trade_tick(
        "A005930",
        {
            "10": "+183300",
            "15": "+00120",
            "13": "4449642",
            "14": "814394",
            "16": "+184100",
            "17": "+184400",
            "18": "+181600",
            "228": "101.76",
        },
    )
    assert buy_tick is not None
    assert buy_tick.symbol == "005930"
    assert buy_tick.price == 183_300
    assert buy_tick.side == TradeDirection.BUY
    assert buy_tick.volume == 120
    assert buy_tick.cum_volume == 4_449_642
    # FID 14 is in million-KRW units (814,394 million KRW = 814,394,000,000 KRW)
    assert buy_tick.cum_trading_value == 814_394_000_000
    assert buy_tick.session_open == 184_100
    assert buy_tick.session_high == 184_400
    assert buy_tick.session_low == 181_600

    sell_tick = parse_ws_trade_tick("A005930", {"10": "+71100", "15": "-00045"})
    assert sell_tick is not None
    assert sell_tick.price == 71_100
    assert sell_tick.side == TradeDirection.SELL
    assert sell_tick.volume == 45
    assert sell_tick.session_open == 0
    assert sell_tick.session_high == 0
    assert sell_tick.session_low == 0

    ob = parse_ws_orderbook(
        "A005930",
        {
            "41": "-71300",
            "42": "+0071400",
            "61": "001000",
            "62": "002000",
            "51": "-71200",
            "52": "+71100",
            "71": "001500",
            "72": "002500",
        },
    )
    assert ob is not None
    assert ob.symbol == "005930"
    assert [lv.price for lv in ob.asks] == [71_300, 71_400]
    assert [lv.price for lv in ob.bids] == [71_200, 71_100]
    assert ob.total_ask_qty == 3_000
    assert ob.total_bid_qty == 4_000

    bal = parse_ws_balance("A005930", {"9001": "A005930", "930": "0010", "931": "-71200", "10": "-71500"})
    assert bal is not None
    assert bal.symbol == "005930"
    assert bal.avg_entry_price == pytest.approx(71_200.0)
    assert bal.current_price == 71_500

    fill = parse_ws_fill(
        "A005930",
        {"9203": "0001", "9001": "A005930", "907": "2", "901": "-71200", "910": "+71200", "911": "0005"},
    )
    assert fill is not None
    assert fill.symbol == "005930"
    assert fill.order_price == 71_200
    assert fill.exec_price == 71_200
    assert fill.exec_qty == 5

    # Incremental unit fill FIDs (915/914) take precedence over cumulative FIDs (911/910)
    unit_fill = parse_ws_fill(
        "A005930",
        {
            "9203": "0002",
            "9001": "A005930",
            "907": "1",
            "900": "10",
            "902": "3",
            "910": "+71050",
            "911": "7",
            "914": "+71100",
            "915": "3",
        },
    )
    assert unit_fill is not None
    assert unit_fill.exec_qty == 3
    assert unit_fill.exec_price == 71_100
    assert unit_fill.unfilled_qty == 3


def test_order_payloads_serialize_strings_and_blank_market_ord_uv() -> None:
    market_payload = build_place_order_payload(
        symbol="A005930",
        quantity=10,
        order_type=OrderType.MARKET,
        price=71_200,  # Must be ignored for market orders!
    )
    assert all(isinstance(v, str) for v in market_payload.values())
    assert market_payload["stk_cd"] == "005930"
    assert market_payload["ord_qty"] == "10"
    assert market_payload["trde_tp"] == "3"
    assert market_payload["ord_uv"] == ""

    limit_payload = build_place_order_payload(
        symbol="A005930",
        quantity=10,
        order_type=OrderType.LIMIT,
        price=71_200,
    )
    assert all(isinstance(v, str) for v in limit_payload.values())
    assert limit_payload["trde_tp"] == "0"
    assert limit_payload["ord_uv"] == "71200"

    amend_payload = build_amend_order_payload(
        orig_order_no="0001",
        symbol="A005930",
        quantity=5,
        price=71_300,
    )
    assert all(isinstance(v, str) for v in amend_payload.values())
    assert amend_payload["stk_cd"] == "005930"
    assert amend_payload["mdfy_qty"] == "5"
    assert amend_payload["mdfy_uv"] == "71300"

    cancel_payload = build_cancel_order_payload(
        orig_order_no="0001",
        symbol="A005930",
        quantity=0,
    )
    assert all(isinstance(v, str) for v in cancel_payload.values())
    assert cancel_payload["stk_cd"] == "005930"
    assert cancel_payload["cncl_qty"] == "0"


def test_ws_register_frame_enforces_empty_item_for_account_streams() -> None:
    frame = build_ws_register_frame(tr_types=["00", "04"], symbols=["A005930"])
    assert frame["data"] == [{"item": [""], "type": ["00", "04"]}]
