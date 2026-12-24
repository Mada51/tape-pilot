"""Offline replay feed and synthetic KRX scalping scenarios."""

from tape_pilot.replay.feed import ReplayFeed, ReplayItem, parse_replay_line
from tape_pilot.replay.scenarios import (
    build_all_scenarios,
    build_scenario_a_breakout_profit,
    build_scenario_b_fake_wash,
    build_scenario_c_false_breakout_sl,
    generate_default_replay_files,
    write_jsonl,
)

__all__ = [
    "ReplayFeed",
    "ReplayItem",
    "build_all_scenarios",
    "build_scenario_a_breakout_profit",
    "build_scenario_b_fake_wash",
    "build_scenario_c_false_breakout_sl",
    "generate_default_replay_files",
    "parse_replay_line",
    "write_jsonl",
]
