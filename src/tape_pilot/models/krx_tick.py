"""2023 revised KRX tick size utilities.

KRX tick table (effective 2023-01-25):
- price < 2,000         -> 1 KRW
- 2,000 <= price < 5,000     -> 5 KRW
- 5,000 <= price < 20,000    -> 10 KRW
- 20,000 <= price < 50,000   -> 50 KRW
- 50,000 <= price < 200,000  -> 100 KRW
- 200,000 <= price < 500,000 -> 500 KRW
- price >= 500,000           -> 1,000 KRW
"""

from __future__ import annotations

import math
from typing import Literal

# (inclusive_lower, exclusive_upper_or_None, tick_size)
_KRX_TICK_TIERS: tuple[tuple[int, int | None, int], ...] = (
    (1, 2_000, 1),
    (2_000, 5_000, 5),
    (5_000, 20_000, 10),
    (20_000, 50_000, 50),
    (50_000, 200_000, 100),
    (200_000, 500_000, 500),
    (500_000, None, 1_000),
)


def get_tick_size(price: int) -> int:
    """Return the KRX tick size in KRW for a positive integer price."""
    if price <= 0:
        raise ValueError(f"KRX price must be positive, got {price}")

    for lower, upper, tick in _KRX_TICK_TIERS:
        if upper is None or lower <= price < upper:
            return tick
    return 1_000


def is_valid_tick_price(price: int) -> bool:
    """Return True if price is positive and aligned to the current KRX tick table."""
    if price <= 0:
        return False
    return price % get_tick_size(price) == 0


def round_to_tick(
    price: float | int,
    mode: Literal["floor", "ceil", "nearest"] = "nearest",
) -> int:
    """Round a positive price to a valid KRX tick price.

    Every tier boundary (2,000 / 5,000 / 20,000 / 50,000 / 200,000 / 500,000) is an exact
    multiple of both adjacent tick sizes, keeping rounding continuous across boundaries.
    """
    if price <= 0:
        raise ValueError(f"KRX price must be positive, got {price}")

    floor_int = math.floor(price)
    if floor_int < 1:
        floor_price = 1
    else:
        floor_tick = get_tick_size(floor_int)
        floor_price = max(1, (floor_int // floor_tick) * floor_tick)

    ceil_int = math.ceil(price)
    ceil_tick = get_tick_size(max(1, ceil_int))
    ceil_price = ((max(1, ceil_int) + ceil_tick - 1) // ceil_tick) * ceil_tick

    if mode == "floor":
        return floor_price
    if mode == "ceil":
        return ceil_price
    if mode == "nearest":
        if (price - floor_price) < (ceil_price - price):
            return floor_price
        return ceil_price
    raise ValueError(f"Unsupported rounding mode: {mode}")


def step_price_by_ticks(price: int, ticks: int) -> int:
    """Move a valid KRX tick price up (ticks > 0) or down (ticks < 0) by N ticks.

    Accurately transitions across KRX tier boundaries (e.g. 2,000 - 1 tick = 1,999,
    2,000 + 1 tick = 2,005).
    """
    if not is_valid_tick_price(price):
        raise ValueError(f"Price {price} is not aligned to a valid KRX tick size")

    current = price
    if ticks > 0:
        for _ in range(ticks):
            current += get_tick_size(current)
    elif ticks < 0:
        for _ in range(-ticks):
            if current <= 1:
                raise ValueError("Cannot step below minimum KRX price of 1 KRW")
            current -= get_tick_size(current - 1)
    return current


def ticks_between(low_price: int, high_price: int) -> int:
    """Return signed number of KRX ticks from low_price to high_price in O(1) time.

    Both prices must be valid KRX tick prices.
    """
    if not is_valid_tick_price(low_price):
        raise ValueError(f"low_price {low_price} is not a valid KRX tick price")
    if not is_valid_tick_price(high_price):
        raise ValueError(f"high_price {high_price} is not a valid KRX tick price")

    if low_price == high_price:
        return 0

    sign = 1
    a, b = low_price, high_price
    if a > b:
        a, b = b, a
        sign = -1

    total = 0
    for lower, upper, tick in _KRX_TICK_TIERS:
        seg_start = max(a, lower)
        seg_end = b if upper is None else min(b, upper)
        if seg_end > seg_start:
            total += (seg_end - seg_start) // tick
    return sign * total
