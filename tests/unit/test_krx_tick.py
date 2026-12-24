"""Unit tests for 2023 revised KRX tick size utilities."""

from __future__ import annotations

import pytest

from tape_pilot.models.krx_tick import (
    get_tick_size,
    is_valid_tick_price,
    round_to_tick,
    step_price_by_ticks,
    ticks_between,
)


@pytest.mark.parametrize(
    ("price", "expected_tick"),
    [
        (1, 1),
        (1_999, 1),
        (2_000, 5),
        (4_995, 5),
        (4_999, 5),
        (5_000, 10),
        (19_990, 10),
        (19_999, 10),
        (20_000, 50),
        (49_950, 50),
        (50_000, 100),
        (199_900, 100),
        (200_000, 500),
        (499_500, 500),
        (500_000, 1_000),
        (1_250_000, 1_000),
    ],
)
def test_get_tick_size_2023_table(price: int, expected_tick: int) -> None:
    assert get_tick_size(price) == expected_tick


def test_get_tick_size_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        get_tick_size(0)
    with pytest.raises(ValueError):
        get_tick_size(-100)


@pytest.mark.parametrize(
    ("price", "valid"),
    [
        (0, False),
        (-50, False),
        (1_999, True),
        (2_000, True),
        (2_001, False),
        (2_005, True),
        (4_995, True),
        (5_005, False),
        (5_010, True),
        (19_990, True),
        (20_010, False),
        (20_050, True),
        (50_050, False),
        (50_100, True),
        (200_100, False),
        (200_500, True),
        (500_500, False),
        (501_000, True),
    ],
)
def test_is_valid_tick_price(price: int, valid: bool) -> None:
    assert is_valid_tick_price(price) is valid


@pytest.mark.parametrize(
    ("raw_price", "mode", "expected"),
    [
        (1_999.4, "floor", 1_999),
        (1_999.4, "ceil", 2_000),
        (1_999.4, "nearest", 1_999),
        (1_999.6, "nearest", 2_000),
        (2_002, "floor", 2_000),
        (2_002, "ceil", 2_005),
        (2_002, "nearest", 2_000),
        (2_003, "nearest", 2_005),
        (4_998, "floor", 4_995),
        (4_998, "ceil", 5_000),
        (4_998, "nearest", 5_000),
        (19_999, "floor", 19_990),
        (19_999, "ceil", 20_000),
        (19_999, "nearest", 20_000),
        (50_040, "floor", 50_000),
        (50_040, "ceil", 50_100),
        (50_040, "nearest", 50_000),
        (50_050, "nearest", 50_100),
        (499_800, "ceil", 500_000),
        (500_400, "floor", 500_000),
        (500_600, "nearest", 501_000),
    ],
)
def test_round_to_tick(raw_price: float | int, mode: str, expected: int) -> None:
    result = round_to_tick(raw_price, mode=mode)  # type: ignore[arg-type]
    assert result == expected
    assert is_valid_tick_price(result)


@pytest.mark.parametrize(
    ("start", "steps", "expected"),
    [
        (1_999, 1, 2_000),
        (2_000, 1, 2_005),
        (2_000, -1, 1_999),
        (2_005, -2, 1_999),
        (4_995, 2, 5_010),
        (5_010, -2, 4_995),
        (20_000, -1, 19_990),
        (20_000, 1, 20_050),
        (50_000, -1, 49_950),
        (50_000, 1, 50_100),
        (200_000, -1, 199_900),
        (200_000, 1, 200_500),
        (500_000, -1, 499_500),
        (500_000, 1, 501_000),
    ],
)
def test_step_price_by_ticks_across_boundaries(start: int, steps: int, expected: int) -> None:
    assert step_price_by_ticks(start, steps) == expected


def test_ticks_between_matches_step_count_across_boundaries() -> None:
    assert ticks_between(1_999, 2_005) == 2
    assert ticks_between(2_005, 1_999) == -2
    assert ticks_between(4_995, 5_010) == 2
    assert ticks_between(19_990, 20_050) == 2
    assert ticks_between(499_500, 501_000) == 2
    assert ticks_between(75_000, 75_000) == 0
