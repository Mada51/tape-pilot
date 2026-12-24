"""Unit tests for market_data ring buffers, VWAP, orderbook wall detection, features, and TickRecorder."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tape_pilot.config import MarketDataConfig
from tape_pilot.kiwoom.schemas import parse_ws_orderbook, parse_ws_trade_tick
from tape_pilot.market_data import (
    MarketDataEngine,
    SymbolMarketBuffer,
    TickRecorder,
    compute_orderbook_features,
    detect_orderbook_wall,
)
from tape_pilot.models.market import (
    OrderbookLevel,
    OrderbookSnapshot,
    TradeDirection,
    TradeTick,
)
from tape_pilot.screener.base import WatchlistMetadata


def test_ring_buffer_window_expiration_and_intraday_vwap() -> None:
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    buf = SymbolMarketBuffer(
        "A005930",
        short_window_seconds=10,
        medium_window_seconds=60,
        long_window_seconds=300,
    )

    # Tick at t0 (will expire from 5m after t0+305s, but remains in intraday VWAP!)
    buf.add_trade(TradeTick(symbol="005930", price=10_000, volume=100, direction=TradeDirection.BUY, timestamp=t0))
    # Tick at t0 + 200s (105s old at t0+305s: inside 5m, outside 1m)
    buf.add_trade(TradeTick(symbol="005930", price=10_200, volume=100, direction=TradeDirection.SELL, timestamp=t0 + timedelta(seconds=200)))
    # Tick at t0 + 280s (inside 1m at t0+305s, outside 10s)
    buf.add_trade(TradeTick(symbol="005930", price=10_300, volume=200, direction=TradeDirection.BUY, timestamp=t0 + timedelta(seconds=280)))
    # Tick at t0 + 305s (inside 10s, 1m, 5m)
    t_now = t0 + timedelta(seconds=305)
    buf.add_trade(TradeTick(symbol="005930", price=10_500, volume=100, direction=TradeDirection.BUY, timestamp=t_now))

    assert len(buf.get_ticks_in_window(10, now=t_now)) == 1
    assert len(buf.get_ticks_in_window(60, now=t_now)) == 2
    assert len(buf.get_ticks_in_window(300, now=t_now)) == 3  # t0 tick expired at 305s > 300s!

    # Intraday cumulative VWAP includes ALL 4 ticks:
    # (10000*100 + 10200*100 + 10300*200 + 10500*100) / 500 = 5,130,000 / 500 = 10,260.0
    assert buf.vwap == pytest.approx(10_260.0)
    expected_dev = ((10_500 - 10_260.0) / 10_260.0) * 100.0
    assert buf.vwap_deviation_pct == pytest.approx(expected_dev)


def test_intraday_vwap_and_session_high_from_0b_fids_with_local_fallback() -> None:
    """Kiwoom 0B FID 14*1e6 / FID 13 anchors real intraday VWAP and FID 16/17/18 anchors session OHLC immediately."""
    t0 = datetime(2026, 12, 24, 1, 59, 3, tzinfo=UTC)
    engine = MarketDataEngine()

    # Exact Samsung Electronics live 0B probe packet: FID 14=814394 (백만원), FID 13=4449642 -> VWAP=183,024.61 KRW
    live_tick = parse_ws_trade_tick(
        "005930",
        {
            "10": "+183300",
            "15": "+5",
            "12": "+1.38",
            "13": "4449642",
            "14": "814394",
            "16": "+184100",
            "17": "+184400",
            "18": "+181600",
            "228": "101.76",
        },
        now=t0,
    )
    assert live_tick is not None
    snap = engine.on_trade(live_tick)
    buf = engine.get_buffer("005930")
    assert buf is not None

    expected_vwap = 814_394_000_000 / 4_449_642  # ~183,024.61 KRW (matches Kiwoom FID 620=183025)
    assert buf.vwap == pytest.approx(expected_vwap, abs=0.01)
    assert snap.price_context.vwap == pytest.approx(expected_vwap, abs=0.05)
    assert snap.price_context.vwap_deviation_pct == pytest.approx(
        ((183_300 - expected_vwap) / expected_vwap) * 100.0,
        abs=0.005,
    )
    # Session open/high/low are initialized immediately from FID 16/17/18 (no 10s fake day-high illusion!)
    assert buf.session_open == 184_100
    assert buf.session_high == 184_400
    assert snap.price_context.session_open == 184_100
    assert snap.price_context.day_high == 184_400
    assert snap.price_context.day_low == 181_600
    assert snap.price_context.from_day_high_pct == pytest.approx(
        ((183_300 - 184_400) / 184_400) * 100.0,
        abs=0.005,
    )

    # New intraday tick above FID 17 advances session_high/day_high seamlessly
    snap2 = engine.on_trade(
        TradeTick(
            symbol="005930",
            price=184_600,
            volume=10,
            direction=TradeDirection.BUY,
            cum_volume=4_449_652,
            cum_trading_value=814_396_000_000,
            session_open=184_100,
            session_high=184_600,
            session_low=181_600,
            timestamp=t0 + timedelta(seconds=1),
        )
    )
    assert snap2.price_context.day_high == 184_600
    assert snap2.price_context.from_day_high_pct == pytest.approx(0.0)

    # Fallback: when cum_volume/cum_trading_value are 0, SymbolMarketBuffer falls back to local VWAP
    local_buf = SymbolMarketBuffer("000660")
    local_buf.add_trade(TradeTick(symbol="000660", price=180_000, volume=100, direction=TradeDirection.BUY, timestamp=t0))
    local_buf.add_trade(TradeTick(symbol="000660", price=181_000, volume=100, direction=TradeDirection.BUY, timestamp=t0 + timedelta(seconds=1)))
    assert local_buf.vwap == pytest.approx(180_500.0)


def test_orderbook_wall_detection_imbalance_and_krx_spread() -> None:
    # Bid level 2 has 1,000 vs others 100 -> avg = 280, multiplier = 1000/280 = 3.57 >= 2.5
    bids = [
        OrderbookLevel(price=19_990, quantity=100),
        OrderbookLevel(price=19_980, quantity=1_000),
        OrderbookLevel(price=19_970, quantity=100),
        OrderbookLevel(price=19_960, quantity=100),
        OrderbookLevel(price=19_950, quantity=100),
    ]
    # Balanced asks -> no wall (max 150 / avg 140 = 1.07 < 2.5)
    asks = [
        OrderbookLevel(price=20_050, quantity=140),
        OrderbookLevel(price=20_100, quantity=150),
        OrderbookLevel(price=20_150, quantity=130),
        OrderbookLevel(price=20_200, quantity=140),
        OrderbookLevel(price=20_250, quantity=140),
    ]
    ob = OrderbookSnapshot(symbol="A005930", bids=bids, asks=asks)

    features = compute_orderbook_features(ob, wall_volume_multiplier=2.5)
    assert features.best_bid == 19_990
    assert features.best_ask == 20_050
    assert features.spread_ticks == 2  # 19,990 -> 20,000 -> 20,050 across 2023 KRX boundary
    assert features.bid_total_5 == 1_400
    assert features.ask_total_5 == 700
    assert features.bid_ask_ratio_5 == pytest.approx(2.0)
    assert features.imbalance_5 == pytest.approx((1_400 - 700) / (1_400 + 700), rel=1e-3)

    assert features.bid_wall is not None
    assert features.bid_wall.side == "BID"
    assert features.bid_wall.level == 2
    assert features.bid_wall.price == 19_980
    assert features.bid_wall.quantity == 1_000
    assert features.bid_wall.multiplier == pytest.approx(3.57, abs=0.01)
    assert features.ask_wall is None

    # Directly verify wall threshold boundary
    assert detect_orderbook_wall(bids, side="BID", multiplier_threshold=4.0) is None


def test_market_data_engine_features_breakout_acceleration_and_metadata() -> None:
    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)
    meta_store = {
        "005930": WatchlistMetadata(
            symbol="005930",
            detection_source="condition:TAPE_EARLY_BREAK",
            first_detected_at=t0,
            last_detected_at=t0 + timedelta(seconds=10),
            reentry_count=2,
            priority=1,
        )
    }
    engine = MarketDataEngine(
        config=MarketDataConfig(short_window_seconds=10, medium_window_seconds=60, long_window_seconds=300),
        metadata_provider=lambda sym: meta_store.get(sym),
    )

    # Prior 10s window [t0+35s .. t0+40s]: balanced buy=100, sell=100 -> prev strength = 100.0
    engine.on_trade(TradeTick(symbol="005930", price=70_000, volume=100, direction=TradeDirection.BUY, timestamp=t0 + timedelta(seconds=35)))
    engine.on_trade(TradeTick(symbol="005930", price=70_100, volume=100, direction=TradeDirection.SELL, timestamp=t0 + timedelta(seconds=38)))

    # Current 10s window [t0+45s .. t0+50s]: strong buy surge (buy=300, sell=100 -> str_10s = 300.0)
    # 4 ticks in last 10s (0.4 tps) vs 6 ticks in 1m (0.1 tps) -> acceleration = 4.0x
    engine.on_trade(TradeTick(symbol="005930", price=70_100, volume=100, direction=TradeDirection.BUY, timestamp=t0 + timedelta(seconds=45)))
    engine.on_trade(TradeTick(symbol="005930", price=70_100, volume=100, direction=TradeDirection.SELL, timestamp=t0 + timedelta(seconds=47)))
    engine.on_trade(TradeTick(symbol="005930", price=70_100, volume=100, direction=TradeDirection.BUY, timestamp=t0 + timedelta(seconds=48)))
    snap = engine.on_trade(
        TradeTick(symbol="005930", price=70_300, volume=100, direction=TradeDirection.BUY, timestamp=t0 + timedelta(seconds=50))
    )

    assert snap.trade_flow.buy_vol_10s == 300
    assert snap.trade_flow.sell_vol_10s == 100
    assert snap.trade_flow.exec_strength_10s == pytest.approx(300.0)
    # Delta vs prev 10s strength (100.0 -> 300.0): +200.0%
    assert snap.trade_flow.exec_strength_delta == pytest.approx(200.0)
    assert snap.trade_flow.ticks_per_sec_10s == pytest.approx(0.4)
    assert snap.trade_flow.ticks_per_sec_1m == pytest.approx(0.1)
    assert snap.trade_flow.tick_acceleration == pytest.approx(4.0)

    # Breakout above prior 1m high (70,100 -> 70,300)
    assert snap.price_context.high_1m == 70_300
    assert snap.price_context.low_1m == 70_000
    assert snap.price_context.breakout_1m_high is True
    assert snap.price_context.breakdown_1m_low is False

    # Metadata wired from WatchlistManager
    assert snap.detection_source == "condition:TAPE_EARLY_BREAK"
    assert snap.detected_elapsed_sec == pytest.approx(50.0)
    assert snap.reentry_count == 2

    payload = snap.to_llm_payload()
    assert payload["meta"] == {
        "source": "condition:TAPE_EARLY_BREAK",
        "elapsed_sec": 50.0,
        "reentry_cnt": 2,
    }


@pytest.mark.asyncio
async def test_tick_recorder_persists_raw_0b_0d_jsonl_roundtrip(tmp_path: Path) -> None:
    out_file = tmp_path / "replays" / "session.jsonl"
    recorder = TickRecorder(output_path=out_file, compress_on_close=False)

    await recorder.record_raw_frame("0B", "A005930", {"10": "+71200", "15": "+120"})
    await recorder.record_raw_frame(
        "0D",
        "A005930",
        {"41": "+71300", "61": "500", "51": "-71200", "71": "900"},
    )
    recorder.close()

    assert recorder.recorded_count == 2
    lines = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["type"] == "0B"
    assert lines[0]["item"] == "005930"

    tick = parse_ws_trade_tick(lines[0]["item"], lines[0]["values"])
    ob = parse_ws_orderbook(lines[1]["item"], lines[1]["values"])
    assert tick is not None and tick.price == 71_200 and tick.side == TradeDirection.BUY
    assert ob is not None and ob.best_ask == 71_300 and ob.best_bid == 71_200
