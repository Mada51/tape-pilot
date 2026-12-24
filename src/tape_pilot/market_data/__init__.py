"""Real-time market data sliding windows, feature aggregation, and JSONL tick recorder."""

from tape_pilot.market_data.features import (
    MarketDataEngine,
    compute_orderbook_features,
    detect_orderbook_wall,
)
from tape_pilot.market_data.recorder import TickRecorder
from tape_pilot.market_data.ring_buffer import (
    SymbolMarketBuffer,
    WindowTradeSummary,
    compute_exec_strength,
)

__all__ = [
    "MarketDataEngine",
    "SymbolMarketBuffer",
    "TickRecorder",
    "WindowTradeSummary",
    "compute_exec_strength",
    "compute_orderbook_features",
    "detect_orderbook_wall",
]
