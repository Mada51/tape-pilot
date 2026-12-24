"""Real-time market data sliding windows, feature aggregation, and JSONL tick recorder."""

from tape_pilot.market_data.candles import (
    SymbolCandleAggregator,
    compute_ema,
    floor_candle_bucket,
)
from tape_pilot.market_data.features import (
    MarketDataEngine,
    compute_orderbook_features,
    detect_orderbook_wall,
)
from tape_pilot.market_data.recorder import (
    TickRecorder,
    cleanup_expired_recordings,
    compress_jsonl_file,
    open_jsonl_text,
)
from tape_pilot.market_data.regime import MarketRegimeTracker
from tape_pilot.market_data.ring_buffer import (
    SymbolMarketBuffer,
    WindowTradeSummary,
    compute_exec_strength,
)
from tape_pilot.market_data.supply import ProgramSupplyCache

__all__ = [
    "MarketDataEngine",
    "MarketRegimeTracker",
    "ProgramSupplyCache",
    "SymbolCandleAggregator",
    "SymbolMarketBuffer",
    "TickRecorder",
    "WindowTradeSummary",
    "cleanup_expired_recordings",
    "compress_jsonl_file",
    "compute_ema",
    "compute_exec_strength",
    "compute_orderbook_features",
    "detect_orderbook_wall",
    "floor_candle_bucket",
    "open_jsonl_text",
]
