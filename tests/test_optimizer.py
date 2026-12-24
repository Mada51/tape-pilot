"""Unit & end-to-end tests for the EOD AI self-improvement loop (PR #9)."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tape_pilot.config import AppSettings, load_strategy_config
from tape_pilot.optimizer.analyzer import analyze_database
from tape_pilot.optimizer.evaluator import (
    AcceptanceGate,
    CandidateEvaluation,
    EvaluationReport,
    SplitMetrics,
    TrainValSplit,
    discover_replay_files,
    evaluate_candidates,
    split_train_val,
)
from tape_pilot.optimizer.pr_creator import (
    CommandResult,
    create_tuning_pr,
    parse_github_owner_repo,
)
from tape_pilot.optimizer.proposer import (
    DEFAULT_EOD_OPTIMIZER_MODEL,
    GeminiOptimizerProposer,
    ParameterCandidate,
    ProposalBatch,
    build_yaml_diff,
    resolve_optimizer_model,
    update_strategy_yaml_text,
    validate_candidate,
)
from tape_pilot.replay.scenarios import generate_default_replay_files
from tape_pilot.storage.database import _SCHEMA_STATEMENTS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _seed_sample_sqlite_db(db_path: Path) -> None:
    """Create a realistic SQLite DB across 3 KST trading days with positions, decisions, orders, and blocked signals."""
    conn = sqlite3.connect(str(db_path))
    try:
        for ddl in _SCHEMA_STATEMENTS:
            conn.execute(ddl)

        # Day 1 (2026-12-21 KST = 2026-12-21T00:10Z): losing HARD_SL trade in NEUTRAL + downtrend + strong sell
        ctx_d1 = json.dumps(
            {
                "candles": {"is_3m_uptrend": False, "trend_3m_label": "DOWNTREND"},
                "market_regime": {"regime": "NEUTRAL", "regime_5m_change_pct": -0.10},
                "program_supply": {"status": "AVAILABLE", "program_delta_5m_krw": -1_200_000_000},
            }
        )
        conn.execute(
            """
            INSERT INTO llm_decisions (
                id, created_at, mode, symbol, detection_source, detected_elapsed_sec,
                trigger_type, input_snapshot_json, decision_json, action, confidence,
                reason, provider, model, latency_ms, is_fallback, risk_approved, context_json
            ) VALUES (?, ?, 'paper', '035420', 'condition:TAPE_EARLY_BREAK', 8.0,
                'ENTRY_FAST_TRACK', '{}', '{}', 'BUY', 0.78, '돌파 진입', 'gemini', 'gemini-helium',
                1600.0, 0, 1, ?)
            """,
            (1, "2026-12-21T00:10:00+00:00", ctx_d1),
        )
        conn.execute(
            """
            INSERT INTO orders (
                internal_order_id, broker_order_no, decision_id, symbol, side, order_type,
                qty, price, filled_qty, avg_fill_price, expected_price, status, created_at, updated_at
            ) VALUES ('ord_d1', 'B1', 1, '035420', 'BUY', 'MARKET', 10, 0, 10, 200000, 200000,
                'FILLED', '2026-12-21T00:10:01+00:00', '2026-12-21T00:10:01+00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO positions (
                symbol, detection_source, entry_price, qty, highest_price, tp_pct, sl_pct,
                exit_price, exit_reason, realized_pnl_krw, realized_pnl_pct, status, opened_at, closed_at
            ) VALUES ('035420', 'condition:TAPE_EARLY_BREAK', 200000, 10, 200500, 1.5, 0.8,
                198000, 'HARD_SL', -24150.0, -1.207, 'CLOSED',
                '2026-12-21T00:10:02+00:00', '2026-12-21T00:11:02+00:00')
            """
        )

        # Day 2 (2026-12-22 KST): gross-positive (+2,000) yet net-negative (-2,200) early LLM_SELL
        ctx_d2 = json.dumps(
            {
                "candles": {"is_3m_uptrend": True, "trend_3m_label": "UPTREND"},
                "market_regime": {"regime": "RISK_ON", "regime_5m_change_pct": 0.30},
                "program_supply": {"status": "AVAILABLE", "program_delta_5m_krw": 400_000_000},
            }
        )
        conn.execute(
            """
            INSERT INTO llm_decisions (
                id, created_at, mode, symbol, detection_source, detected_elapsed_sec,
                trigger_type, input_snapshot_json, decision_json, action, confidence,
                reason, provider, model, latency_ms, is_fallback, risk_approved, context_json
            ) VALUES (?, ?, 'paper', '005380', 'condition:TAPE_EARLY_BREAK', 12.0,
                'ENTRY_MOMENTUM', '{}', '{}', 'BUY', 0.72, '수급 진입', 'gemini', 'gemini-helium',
                1400.0, 0, 1, ?)
            """,
            (2, "2026-12-22T00:20:00+00:00", ctx_d2),
        )
        conn.execute(
            """
            INSERT INTO orders (
                internal_order_id, broker_order_no, decision_id, symbol, side, order_type,
                qty, price, filled_qty, avg_fill_price, expected_price, status, created_at, updated_at
            ) VALUES ('ord_d2', 'B2', 2, '005380', 'BUY', 'MARKET', 10, 0, 10, 200000, 200000,
                'FILLED', '2026-12-22T00:20:01+00:00', '2026-12-22T00:20:01+00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO positions (
                symbol, detection_source, entry_price, qty, highest_price, tp_pct, sl_pct,
                exit_price, exit_reason, realized_pnl_krw, realized_pnl_pct, status, opened_at, closed_at
            ) VALUES ('005380', 'condition:TAPE_EARLY_BREAK', 200000, 10, 200500, 1.5, 0.8,
                200200, 'LLM_SELL', -2200.0, -0.11, 'CLOSED',
                '2026-12-22T00:20:02+00:00', '2026-12-22T00:20:32+00:00')
            """
        )

        # Day 3 (2026-12-23 KST): strong TRAILING_STOP win in RISK_ON + UPTREND + STRONG_BUY
        ctx_d3 = json.dumps(
            {
                "candles": {"is_3m_uptrend": True, "trend_3m_label": "UPTREND"},
                "market_regime": {"regime": "RISK_ON", "regime_5m_change_pct": 0.40},
                "program_supply": {"status": "AVAILABLE", "program_delta_5m_krw": 1_500_000_000},
            }
        )
        conn.execute(
            """
            INSERT INTO llm_decisions (
                id, created_at, mode, symbol, detection_source, detected_elapsed_sec,
                trigger_type, input_snapshot_json, decision_json, action, confidence,
                reason, provider, model, latency_ms, is_fallback, risk_approved, context_json
            ) VALUES (?, ?, 'paper', '005930', 'condition:TAPE_EARLY_BREAK', 7.0,
                'ENTRY_FAST_TRACK', '{}', '{}', 'BUY', 0.85, '강한 돌파', 'gemini', 'gemini-helium',
                1500.0, 0, 1, ?)
            """,
            (3, "2026-12-23T00:15:00+00:00", ctx_d3),
        )
        conn.execute(
            """
            INSERT INTO orders (
                internal_order_id, broker_order_no, decision_id, symbol, side, order_type,
                qty, price, filled_qty, avg_fill_price, expected_price, status, created_at, updated_at
            ) VALUES ('ord_d3', 'B3', 3, '005930', 'BUY', 'MARKET', 20, 0, 20, 70000, 70000,
                'FILLED', '2026-12-23T00:15:01+00:00', '2026-12-23T00:15:01+00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO positions (
                symbol, detection_source, entry_price, qty, highest_price, tp_pct, sl_pct,
                exit_price, exit_reason, realized_pnl_krw, realized_pnl_pct, status, opened_at, closed_at
            ) VALUES ('005930', 'condition:TAPE_EARLY_BREAK', 70000, 20, 71500, 1.5, 0.8,
                71100, 'TRAILING_STOP', 19000.0, 1.357, 'CLOSED',
                '2026-12-23T00:15:02+00:00', '2026-12-23T00:17:02+00:00')
            """
        )

        # Blocked signals across days
        conn.execute(
            """
            INSERT INTO blocked_signals (
                created_at, mode, symbol, detection_source, block_key, block_reason,
                last_price, vwap_gap_pct, buy_ratio_10s, exec_strength_10s, context_json
            ) VALUES
                ('2026-12-22T00:25:00+00:00', 'paper', '000660', 'condition:TAPE_EARLY_BREAK',
                 'fake_bid_wall_wash', 'fake_bid_wall_wash(ratio=4.2)', 180000, 0.6, 0.42, 95.0, ?),
                ('2026-12-23T00:25:00+00:00', 'paper', '000660', 'condition:TAPE_EARLY_BREAK',
                 'fake_bid_wall_wash', 'fake_bid_wall_wash(ratio=4.5)', 181000, 0.8, 0.40, 92.0, ?),
                ('2026-12-23T00:30:00+00:00', 'paper', '035720', 'condition:TAPE_EARLY_BREAK',
                 'market_regime_risk_off', 'market_regime_risk_off(-0.35%)', 45000, 0.4, 0.70, 150.0, ?)
            """,
            (ctx_d2, ctx_d3, ctx_d1),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. EOD Analyzer Tests
# ---------------------------------------------------------------------------


def test_analyzer_metrics_context_breakdowns_and_lookback(tmp_path: Path) -> None:
    db_path = tmp_path / "eod_test.db"
    _seed_sample_sqlite_db(db_path)

    full = analyze_database(db_path, initial_equity_krw=10_000_000)
    assert full.trading_dates == ["2026-12-21", "2026-12-22", "2026-12-23"]
    assert full.total_trades == 3
    assert full.win_count == 1
    assert full.loss_count == 2
    assert full.win_rate_pct == pytest.approx(33.33, abs=0.05)
    # Gross = -20000 + 2000 + 22000 = +4000; Net = -24150 - 2200 + 19000 = -7350
    assert full.gross_pnl_krw == pytest.approx(4000.0)
    assert full.net_pnl_krw == pytest.approx(-7350.0)
    assert full.total_cost_krw == pytest.approx(11350.0)
    assert full.gross_positive_net_negative_count == 1
    assert full.avg_hold_seconds == pytest.approx((60.0 + 30.0 + 120.0) / 3.0)
    assert full.max_drawdown_krw == pytest.approx(26350.0)
    assert full.max_drawdown_pct > 0.0

    # Dimensional breakdowns
    assert set(full.by_exit_reason.keys()) == {"HARD_SL", "LLM_SELL", "TRAILING_STOP"}
    assert full.by_trigger_type["ENTRY_FAST_TRACK"].trade_count == 2
    assert full.by_trigger_type["ENTRY_MOMENTUM"].trade_count == 1
    assert full.by_detection_source["condition:TAPE_EARLY_BREAK"].trade_count == 3
    assert full.by_market_regime["RISK_ON"].trade_count == 2
    assert full.by_market_regime["NEUTRAL"].trade_count == 1
    assert full.by_3m_uptrend["UPTREND"].trade_count == 2
    assert full.by_3m_uptrend["NOT_UPTREND"].trade_count == 1
    assert "STRONG_SELL (<=-10억)" in full.by_program_delta_5m
    assert "STRONG_BUY (>=+10억)" in full.by_program_delta_5m

    # Loss patterns & blocked signals
    assert len(full.top_loss_patterns) == 2
    assert full.top_loss_patterns[0].exit_reason == "HARD_SL"
    assert full.blocked_signals_total == 3
    assert full.top_blocked_signals[0].block_key == "fake_bid_wall_wash"
    assert full.top_blocked_signals[0].count == 2

    # Lookback filter: latest 2 distinct trading days (2026-12-22 & 2026-12-23)
    recent = analyze_database(db_path, lookback_days=2, initial_equity_krw=10_000_000)
    assert recent.trading_dates == ["2026-12-22", "2026-12-23"]
    assert recent.total_trades == 2
    assert recent.net_pnl_krw == pytest.approx(16800.0)


# ---------------------------------------------------------------------------
# 2. Proposer Whitelist, Hard Bounds & Cost-Defense Invariant Tests
# ---------------------------------------------------------------------------


def test_proposer_blocks_non_whitelisted_keys_and_enforces_cost_invariants() -> None:
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")

    # 1. Forbidden / non-whitelisted security & risk keys must be rejected
    forbidden_patches = [
        {"mode": "live"},
        {"preset": "conservative"},
        {"kiwoom.market_data_source": "real_readonly"},
        {"execution.backend": "virtual"},
        {"risk.daily_max_loss_pct": -15.0},
        {"screener.allow_fallback_trading": 1},
        {"risk.max_positions": 10},
    ]
    for patch in forbidden_patches:
        cand = ParameterCandidate(
            name="forbidden_attempt",
            hypothesis="try modifying blocked key",
            parameter_patch=patch,  # type: ignore[arg-type]
            expected_effect="must fail",
        )
        res = validate_candidate(cand, strategy)
        assert res.accepted is False
        assert any(r.startswith("non_whitelisted_param:") for r in res.rejection_reasons)

    # 2. Out-of-bounds & bool rejection
    oob = validate_candidate(
        ParameterCandidate(
            name="oob",
            hypothesis="too extreme",
            parameter_patch={"triggers.min_vwap_gap_pct": 9.9},
            expected_effect="reject",
        ),
        strategy,
    )
    assert oob.accepted is False
    assert any(r.startswith("out_of_bounds:") for r in oob.rejection_reasons)

    # 3. Cost-defense invariant: trailing_stop_activation_pct - trailing_stop_pct >= 0.35
    bad_trailing = validate_candidate(
        ParameterCandidate(
            name="bad_trailing_spread",
            hypothesis="tight trailing eats round-trip cost",
            parameter_patch={
                "risk.trailing_stop_activation_pct": 0.75,
                "risk.trailing_stop_pct": 0.45,  # spread = 0.30 < 0.35!
            },
            expected_effect="reject",
        ),
        strategy,
    )
    assert bad_trailing.accepted is False
    assert any("cost_invariant_violation:trailing_activation" in r for r in bad_trailing.rejection_reasons)

    # 4. Cost-defense invariant: min_hold_sec_for_llm_exit >= 30.0
    bad_hold = validate_candidate(
        ParameterCandidate(
            name="too_short_hold",
            hypothesis="churn early",
            parameter_patch={"triggers.min_hold_sec_for_llm_exit": 20.0},
            expected_effect="reject",
        ),
        strategy,
    )
    assert bad_hold.accepted is False
    assert any("out_of_bounds:triggers.min_hold_sec_for_llm_exit" in r for r in bad_hold.rejection_reasons)

    # 5. Valid patch passes and preserves comments in YAML text
    good = validate_candidate(
        ParameterCandidate(
            name="valid_cost_safe_tune",
            hypothesis="raise hold grace and widen trailing activation margin",
            parameter_patch={
                "triggers.min_hold_sec_for_llm_exit": 60.0,
                "triggers.position_review_interval_seconds": 120,
                "risk.trailing_stop_activation_pct": 1.0,
                "risk.trailing_stop_pct": 0.45,
            },
            expected_effect="improve net profit",
        ),
        strategy,
    )
    assert good.accepted is True
    assert good.patched_strategy is not None
    assert good.patched_strategy.triggers.min_hold_sec_for_llm_exit == pytest.approx(60.0)
    assert good.patched_strategy.risk.trailing_stop_activation_pct == pytest.approx(1.0)

    orig_yaml = (REPO_ROOT / "config" / "strategy.yaml").read_text(encoding="utf-8")
    patched_yaml = update_strategy_yaml_text(orig_yaml, good.normalized_patch)
    assert "# 진입 후 최소 보유 유예시간" in patched_yaml  # inline Korean comment preserved!
    diff = build_yaml_diff(orig_yaml, patched_yaml)
    assert "-  min_hold_sec_for_llm_exit: 45.0" in diff
    assert "+  min_hold_sec_for_llm_exit: 60" in diff


@pytest.mark.asyncio
async def test_gemini_optimizer_proposer_uses_neon_model_and_thinking_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EOD_OPTIMIZER_MODEL", "gemini-4-neon-custom")
    assert resolve_optimizer_model() == "gemini-4-neon-custom"
    monkeypatch.delenv("EOD_OPTIMIZER_MODEL", raising=False)
    assert resolve_optimizer_model(AppSettings(_env_file=None)) == DEFAULT_EOD_OPTIMIZER_MODEL

    captured: dict[str, Any] = {}

    class _FakeModels:
        async def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            batch = ProposalBatch(
                summary="Neon proposal",
                candidates=[
                    ParameterCandidate(
                        name="neon_tune_1",
                        hypothesis="reduce early churn",
                        parameter_patch={"triggers.min_hold_sec_for_llm_exit": 60.0},
                        expected_effect="higher net pnl",
                    )
                ],
            )
            return SimpleNamespace(text=batch.model_dump_json())

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    proposer = GeminiOptimizerProposer(
        api_key="dummy-key",
        model="gemini-4-neon",
        thinking_level="high",
        genai_client=fake_client,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    from tape_pilot.optimizer.analyzer import DiagnosticReport

    batch = await proposer.propose(DiagnosticReport(), strategy)
    assert captured["model"] == "gemini-4-neon"
    assert captured["config"].thinking_config.thinking_level.name == "HIGH"
    assert len(batch.candidates) == 1
    assert batch.candidates[0].name == "neon_tune_1"


# ---------------------------------------------------------------------------
# 3. Train/Val 70:30 Chronological Split & Overfitting NO_CHANGE Tests
# ---------------------------------------------------------------------------


def test_discover_and_split_train_val_multi_and_single_file_gz(tmp_path: Path) -> None:
    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()

    # Synthetic files must be excluded
    (replay_dir / "sample_all_scenarios.jsonl").write_text("{}\n", encoding="utf-8")
    (replay_dir / "scenario_a.jsonl").write_text("{}\n", encoding="utf-8")

    # 10 production recordings (mix of .jsonl and .jsonl.gz + duplicate stem)
    for day in range(1, 11):
        name = f"tape_202612{day:02d}_0905.jsonl"
        if day % 2 == 0:
            with gzip.open(replay_dir / f"{name}.gz", "wt", encoding="utf-8") as gz:
                gz.write("{}\n")
        else:
            (replay_dir / name).write_text("{}\n", encoding="utf-8")
    # Duplicate stem: .jsonl.gz should be preferred over .jsonl
    with gzip.open(replay_dir / "tape_20261201_0905.jsonl.gz", "wt", encoding="utf-8") as gz:
        gz.write("{}\n")

    found = discover_replay_files(replay_dir)
    assert len(found) == 10
    assert found[0].name == "tape_20261201_0905.jsonl.gz"
    assert all(p.name.startswith("tape_") for p in found)

    split, train_paths, val_paths = split_train_val(found, work_dir=tmp_path / "slices", train_ratio=0.70)
    assert split.mode == "multi_file"
    assert len(train_paths) == 7
    assert len(val_paths) == 3
    assert [p.name for p in train_paths][-1] < [p.name for p in val_paths][0]

    # Single-file (.jsonl.gz) chronological event-time 70/30 split
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    single_gz = single_dir / "tape_20261224_0905.jsonl.gz"
    base_ts = datetime(2026, 12, 24, 0, 5, 0, tzinfo=UTC)
    lines = [
        json.dumps({"ts": base_ts.isoformat(), "type": "02", "item": "005930", "action": "I", "condition_name": "TAPE_EARLY_BREAK"})
    ]
    for sec in range(1, 101):
        ts = base_ts + timedelta(seconds=sec)
        lines.append(
            json.dumps(
                {
                    "ts": ts.isoformat(),
                    "type": "0B",
                    "item": "005930",
                    "values": {"10": "+70000", "15": "+10", "13": str(sec * 10), "14": "10", "228": "120.0", "12": "+1.0"},
                }
            )
        )
    with gzip.open(single_gz, "wt", encoding="utf-8") as gz:
        gz.write("\n".join(lines) + "\n")

    s_split, s_train, s_val = split_train_val([single_gz], work_dir=tmp_path / "single_slices", train_ratio=0.70)
    assert s_split.mode == "single_file_time"
    assert s_split.split_cutoff_iso is not None
    train_lines = s_train[0].read_text(encoding="utf-8").splitlines()
    val_lines = s_val[0].read_text(encoding="utf-8").splitlines()
    # Train has t=0..70 (71 lines); Val has carried-over 02 SNAPSHOT + t=71..100 (31 lines)
    assert len(train_lines) == 71
    assert len(val_lines) == 31
    assert json.loads(val_lines[0])["type"] == "02"
    assert json.loads(val_lines[0])["action"] == "SNAPSHOT"


def test_acceptance_gate_rejects_overfit_and_mdd_worsening_candidates() -> None:
    gate = AcceptanceGate(min_val_improvement_krw=0.0)
    base_train = SplitMetrics(net_pnl_krw=10_000, win_rate_pct=50.0, trade_count=4, max_drawdown_pct=1.0)
    base_val = SplitMetrics(net_pnl_krw=5_000, win_rate_pct=50.0, trade_count=2, max_drawdown_pct=0.8)

    # Overfit: Train skyrockets (+90,000), but Val drops (-5,000) -> MUST REJECT (NO_CHANGE)
    ok_overfit, reasons_overfit = gate.judge(
        baseline_train=base_train,
        baseline_val=base_val,
        cand_train=SplitMetrics(net_pnl_krw=90_000, win_rate_pct=90.0, trade_count=4, max_drawdown_pct=0.5),
        cand_val=SplitMetrics(net_pnl_krw=-5_000, win_rate_pct=0.0, trade_count=2, max_drawdown_pct=0.7),
        regression_passed=True,
    )
    assert ok_overfit is False
    assert any("val_net_pnl_not_improved" in r for r in reasons_overfit)

    # Val MDD worsens (1.5% > 0.8%) -> MUST REJECT
    ok_mdd, reasons_mdd = gate.judge(
        baseline_train=base_train,
        baseline_val=base_val,
        cand_train=SplitMetrics(net_pnl_krw=12_000, win_rate_pct=60.0, trade_count=4, max_drawdown_pct=0.9),
        cand_val=SplitMetrics(net_pnl_krw=15_000, win_rate_pct=70.0, trade_count=2, max_drawdown_pct=1.5),
        regression_passed=True,
    )
    assert ok_mdd is False
    assert any("val_mdd_worsened" in r for r in reasons_mdd)

    # Train degrades -> MUST REJECT
    ok_train_deg, reasons_train_deg = gate.judge(
        baseline_train=base_train,
        baseline_val=base_val,
        cand_train=SplitMetrics(net_pnl_krw=8_000, win_rate_pct=40.0, trade_count=4, max_drawdown_pct=1.0),
        cand_val=SplitMetrics(net_pnl_krw=12_000, win_rate_pct=70.0, trade_count=2, max_drawdown_pct=0.5),
        regression_passed=True,
    )
    assert ok_train_deg is False
    assert any("train_net_pnl_degraded" in r for r in reasons_train_deg)

    # Regression fails -> MUST REJECT
    ok_reg, reasons_reg = gate.judge(
        baseline_train=base_train,
        baseline_val=base_val,
        cand_train=SplitMetrics(net_pnl_krw=12_000, max_drawdown_pct=0.8),
        cand_val=SplitMetrics(net_pnl_krw=12_000, max_drawdown_pct=0.6),
        regression_passed=False,
    )
    assert ok_reg is False
    assert "regression_gate_failed" in reasons_reg

    # Clean win across Train + Val + MDD + Regression -> PASS
    ok_win, _ = gate.judge(
        baseline_train=base_train,
        baseline_val=base_val,
        cand_train=SplitMetrics(net_pnl_krw=12_000, max_drawdown_pct=0.8),
        cand_val=SplitMetrics(net_pnl_krw=15_000, max_drawdown_pct=0.6),
        regression_passed=True,
    )
    assert ok_win is True


# ---------------------------------------------------------------------------
# 4. End-to-End --dry-run Pipeline Test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_dry_run_pipeline_analysis_mock_propose_replay_and_report(tmp_path: Path) -> None:
    import sys

    spec = importlib.util.spec_from_file_location(
        "run_eod_optimizer", REPO_ROOT / "scripts" / "run_eod_optimizer.py"
    )
    assert spec and spec.loader
    cli_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cli_mod
    spec.loader.exec_module(cli_mod)

    # Verify CLI defaults: --dry-run is True by default, --create-pr disables dry_run
    default_args = cli_mod.build_arg_parser().parse_args([])
    assert default_args.dry_run is True
    pr_args = cli_mod.build_arg_parser().parse_args(["--create-pr", "--provider", "mock"])
    assert pr_args.dry_run is False
    assert pr_args.provider == "mock"

    # Seed SQLite DB and two real-style production recordings (.jsonl + .jsonl.gz)
    db_path = tmp_path / "tape_pilot.db"
    _seed_sample_sqlite_db(db_path)

    replay_dir = tmp_path / "replays"
    generated = generate_default_replay_files(replay_dir)
    sample_text = generated["all"].read_text(encoding="utf-8")
    (replay_dir / "tape_20261222_0905.jsonl").write_text(sample_text, encoding="utf-8")
    with gzip.open(replay_dir / "tape_20261223_0905.jsonl.gz", "wt", encoding="utf-8") as gz:
        gz.write(sample_text)

    report_dir = tmp_path / "reports"
    out_buf = io.StringIO()
    result = await cli_mod.run_eod_pipeline(
        db_path=db_path,
        strategy_config_path=REPO_ROOT / "config" / "strategy.yaml",
        replay_dir=replay_dir,
        report_dir=report_dir,
        regression_file=generated["all"],
        provider="mock",
        dry_run=True,
        settings=AppSettings(_env_file=None),
        out=out_buf,
    )

    assert result.diagnostic.total_trades == 3
    assert len(result.validated_candidates) == 3
    assert all(vc.accepted for vc in result.validated_candidates)
    assert result.evaluation.split.mode == "multi_file"
    assert result.evaluation.split.total_source_files == 2
    assert result.evaluation.baseline_regression_passed is True
    assert result.evaluation.verdict in ("NO_CHANGE", "CANDIDATE_SELECTED")
    assert result.pr_result.created is False
    assert result.pr_result.status == "dry_run"

    # Verify Markdown report file saved with expected sections & A/B table
    assert result.report_path.exists()
    assert result.report_path.name.startswith("eod_") and result.report_path.suffix == ".md"
    md = result.report_path.read_text(encoding="utf-8")
    assert "## 2. EOD 정량 진단 (SQLite)" in md
    assert "## 4. Baseline vs Candidate Train/Val A/B 성과 비교" in md
    assert "| **Baseline** | Train (70%) |" in md
    assert "| **Baseline** | Val (30%) |" in md

    # Also test evaluate_candidates NO_CHANGE when candidate strictly degrades or equals baseline
    base_strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    no_op_cand = validate_candidate(
        ParameterCandidate(
            name="no_effect_candidate",
            hypothesis="no improvement on val",
            parameter_patch={"triggers.post_exit_cooldown_sec": 180.0},
            expected_effect="none",
        ),
        base_strategy,
    )
    eval_no_change = await evaluate_candidates(
        baseline_strategy=base_strategy,
        validated_candidates=[no_op_cand],
        replay_dir=replay_dir,
        regression_file=generated["all"],
    )
    assert eval_no_change.verdict == "NO_CHANGE"
    assert eval_no_change.winner_name is None


# ---------------------------------------------------------------------------
# 5. Safe PR Creator Tests (Git / gh / REST API Mock — Zero Auto-Merge)
# ---------------------------------------------------------------------------


def _sample_winning_evaluation() -> EvaluationReport:
    return EvaluationReport(
        verdict="CANDIDATE_SELECTED",
        verdict_reason="winner=tighten_entry_momentum_filter",
        split=TrainValSplit(
            mode="multi_file",
            total_source_files=4,
            train_files=["t1", "t2", "t3"],
            val_files=["v1"],
        ),
        baseline_train=SplitMetrics(net_pnl_krw=10_000, win_rate_pct=50.0, trade_count=4, max_drawdown_pct=1.0),
        baseline_val=SplitMetrics(net_pnl_krw=-5_000, win_rate_pct=33.3, trade_count=3, max_drawdown_pct=1.2),
        baseline_regression_passed=True,
        baseline_regression_detail="ok",
        candidates=[
            CandidateEvaluation(
                name="tighten_entry_momentum_filter",
                hypothesis="Entry filter cuts false breakouts",
                expected_effect="Higher validation net PnL",
                parameter_patch={"triggers.min_hold_sec_for_llm_exit": 60.0},
                train=SplitMetrics(net_pnl_krw=15_000, win_rate_pct=60.0, trade_count=4, max_drawdown_pct=0.8),
                val=SplitMetrics(net_pnl_krw=12_000, win_rate_pct=66.7, trade_count=3, max_drawdown_pct=0.7),
                regression_passed=True,
                regression_detail="ok",
                passed_gate=True,
                gate_reasons=["val_pnl_improved(+17,000원)"],
                val_pnl_delta_krw=17_000.0,
                train_pnl_delta_krw=5_000.0,
                val_mdd_delta_pct=-0.5,
            )
        ],
        winner_name="tighten_entry_momentum_filter",
    )


def test_pr_creator_gh_and_rest_fallback_never_pushes_main_or_merges(tmp_path: Path) -> None:
    assert parse_github_owner_repo("https://github.com/Mada51/tape-pilot.git") == ("Mada51", "tape-pilot")
    assert parse_github_owner_repo("git@github.com:Mada51/tape-pilot.git") == ("Mada51", "tape-pilot")

    # Setup mock repo root containing a copy of config/strategy.yaml
    repo_root = tmp_path / "repo"
    (repo_root / "config").mkdir(parents=True)
    orig_yaml = (REPO_ROOT / "config" / "strategy.yaml").read_text(encoding="utf-8")
    (repo_root / "config" / "strategy.yaml").write_text(orig_yaml, encoding="utf-8")

    evaluation = _sample_winning_evaluation()
    from tape_pilot.optimizer.analyzer import DiagnosticReport

    diagnostic = DiagnosticReport(total_trades=10, trading_dates=["2026-12-23"], net_pnl_krw=-5000.0)
    fixed_kst = datetime(2026, 12, 24, 15, 45, tzinfo=UTC)

    # --- Case A: Successful gh pr create ---
    recorded_cmds: list[list[str]] = []

    def _mock_run_gh(args: list[str], cwd: Path) -> CommandResult:
        del cwd
        recorded_cmds.append(list(args))
        if args[:3] == ["git", "worktree", "add"]:
            wt_path = Path(args[5])
            (wt_path / "config").mkdir(parents=True, exist_ok=True)
            (wt_path / "config" / "strategy.yaml").write_text(orig_yaml, encoding="utf-8")
            return CommandResult(returncode=0)
        if args[:3] == ["gh", "pr", "create"]:
            return CommandResult(returncode=0, stdout="https://github.com/Mada51/tape-pilot/pull/99\n")
        return CommandResult(returncode=0)

    res_gh = create_tuning_pr(
        repo_root=repo_root,
        diagnostic=diagnostic,
        evaluation=evaluation,
        now_kst=fixed_kst,
        run_cmd=_mock_run_gh,
    )
    assert res_gh.created is True
    assert res_gh.method == "gh"
    assert res_gh.pr_url == "https://github.com/Mada51/tape-pilot/pull/99"
    assert res_gh.branch is not None and res_gh.branch.startswith("auto-tune/")
    # Production checkout config/strategy.yaml MUST remain completely untouched!
    assert (repo_root / "config" / "strategy.yaml").read_text(encoding="utf-8") == orig_yaml
    # Verify NO push to main and NO merge commands anywhere
    push_cmds = [c for c in recorded_cmds if c[:2] == ["git", "push"]]
    assert len(push_cmds) == 1
    assert push_cmds[0][-1].startswith("auto-tune/")
    assert "main" not in push_cmds[0]
    assert not any("merge" in " ".join(c).lower() for c in recorded_cmds)
    assert any(c[:3] == ["git", "worktree", "remove"] for c in recorded_cmds)

    # --- Case B: gh fails -> GitHub REST API fallback via GITHUB_TOKEN ---
    http_calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _mock_run_rest_fallback(args: list[str], cwd: Path) -> CommandResult:
        del cwd
        if args[:3] == ["git", "worktree", "add"]:
            wt_path = Path(args[5])
            (wt_path / "config").mkdir(parents=True, exist_ok=True)
            (wt_path / "config" / "strategy.yaml").write_text(orig_yaml, encoding="utf-8")
            return CommandResult(returncode=0)
        if args[:3] == ["gh", "pr", "create"]:
            return CommandResult(returncode=1, stderr="gh not authenticated")
        if args[:3] == ["git", "remote", "get-url"]:
            return CommandResult(returncode=0, stdout="https://github.com/Mada51/tape-pilot.git\n")
        return CommandResult(returncode=0)

    def _mock_http_post(url: str, headers: dict[str, str], payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        http_calls.append((url, headers, payload))
        return 201, {"html_url": "https://github.com/Mada51/tape-pilot/pull/100"}

    res_api = create_tuning_pr(
        repo_root=repo_root,
        diagnostic=diagnostic,
        evaluation=evaluation,
        now_kst=fixed_kst,
        github_token="ghp_dummy_token",
        run_cmd=_mock_run_rest_fallback,
        http_post=_mock_http_post,
    )
    assert res_api.created is True
    assert res_api.method == "github_rest_api"
    assert res_api.pr_url == "https://github.com/Mada51/tape-pilot/pull/100"
    assert len(http_calls) == 1
    api_url, _, payload = http_calls[0]
    assert api_url == "https://api.github.com/repos/Mada51/tape-pilot/pulls"
    assert payload["base"] == "main"
    assert payload["head"].startswith("auto-tune/")
    assert "자동 머지 비활성화" in payload["body"]
    assert "Train / Validation A/B" in payload["body"]

    # --- Case C: pytest fails -> aborts BEFORE push/PR and still cleans up worktree ---
    failed_cmds: list[list[str]] = []

    def _mock_pytest_fail(args: list[str], cwd: Path) -> CommandResult:
        del cwd
        failed_cmds.append(list(args))
        if args[:3] == ["git", "worktree", "add"]:
            wt_path = Path(args[5])
            (wt_path / "config").mkdir(parents=True, exist_ok=True)
            (wt_path / "config" / "strategy.yaml").write_text(orig_yaml, encoding="utf-8")
            return CommandResult(returncode=0)
        if Path(args[0]).name == "pytest":
            return CommandResult(returncode=1, stderr="1 failed")
        return CommandResult(returncode=0)

    res_fail = create_tuning_pr(
        repo_root=repo_root,
        diagnostic=diagnostic,
        evaluation=evaluation,
        now_kst=fixed_kst,
        run_cmd=_mock_pytest_fail,
    )
    assert res_fail.created is False
    assert res_fail.status == "pytest_failed"
    assert not any(c[:2] == ["git", "push"] for c in failed_cmds)
    assert not any(c[:2] == ["gh", "pr"] for c in failed_cmds)
    assert any(c[:3] == ["git", "worktree", "remove"] for c in failed_cmds)

    # --- Case D: NO_CHANGE skips all git operations ---
    no_change_cmds: list[list[str]] = []
    res_skip = create_tuning_pr(
        repo_root=repo_root,
        diagnostic=diagnostic,
        evaluation=EvaluationReport(
            verdict="NO_CHANGE",
            verdict_reason="all_candidates_rejected",
            split=TrainValSplit(mode="multi_file"),
        ),
        run_cmd=lambda args, cwd: (no_change_cmds.append(args), CommandResult(0))[1],
    )
    assert res_skip.created is False
    assert res_skip.status == "skipped_no_change"
    assert no_change_cmds == []


# ---------------------------------------------------------------------------
# 6. PR #10 Performance, Equivalence, Regular-Hours Filtering & Progress Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_dashboard_and_fast_eval_never_call_get_daily_summary_during_ticks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify neither `--no-dashboard` nor `fast_eval=True` calls `get_daily_summary` during tick handling."""
    from tape_pilot.config import BotMode, LLMProviderType
    from tape_pilot.llm_agent.client import MockLLMClient
    from tape_pilot.main import TradingOrchestrator
    from tape_pilot.storage.repository import TradeRepository

    generated = generate_default_replay_files(tmp_path / "scenarios")
    sample_file = generated["all"]
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")

    for label, fast_eval, db_path in (
        ("no_dashboard_std", False, tmp_path / "no_dash.db"),
        ("fast_eval_mem", True, Path(":memory:")),
    ):
        call_phases: list[str] = []
        blocked_db_writes: list[str] = []
        phase_state = {"in_shutdown": False}
        orig_get_daily_summary = TradeRepository.get_daily_summary
        orig_insert_blocked = TradeRepository.insert_blocked_signal
        orig_shutdown = TradingOrchestrator.shutdown

        async def _spy_summary(
            self: TradeRepository,
            *args: Any,
            _orig: Any = orig_get_daily_summary,
            _phases: list[str] = call_phases,
            _state: dict[str, bool] = phase_state,
            **kwargs: Any,
        ) -> Any:
            _phases.append("shutdown" if _state["in_shutdown"] else "during_ticks")
            return await _orig(self, *args, **kwargs)

        async def _spy_blocked(
            self: TradeRepository,
            *args: Any,
            _orig: Any = orig_insert_blocked,
            _writes: list[str] = blocked_db_writes,
            **kwargs: Any,
        ) -> Any:
            _writes.append(str(kwargs.get("block_key", "blocked")))
            return await _orig(self, *args, **kwargs)

        async def _spy_shutdown(
            self: TradingOrchestrator,
            *args: Any,
            _orig: Any = orig_shutdown,
            _state: dict[str, bool] = phase_state,
            **kwargs: Any,
        ) -> Any:
            _state["in_shutdown"] = True
            try:
                return await _orig(self, *args, **kwargs)
            finally:
                _state["in_shutdown"] = False

        monkeypatch.setattr(TradeRepository, "get_daily_summary", _spy_summary)
        monkeypatch.setattr(TradeRepository, "insert_blocked_signal", _spy_blocked)
        monkeypatch.setattr(TradingOrchestrator, "shutdown", _spy_shutdown)

        settings = AppSettings(
            _env_file=None,
            bot_mode=BotMode.REPLAY,
            llm_provider=LLMProviderType.MOCK,
            sqlite_db_path=db_path,
            replay_file_path=sample_file,
            replay_speed=0.0,
            dashboard_enabled=False,
        )
        export_dir = tmp_path / f"exports_{label}"
        orch = TradingOrchestrator(
            settings=settings,
            strategy=strategy,
            llm_provider=MockLLMClient(timeout_seconds=strategy.llm.timeout_seconds),
            enable_dashboard=False,
            fast_eval=fast_eval,
            replay_file_path=sample_file,
            replay_speed=0.0,
            export_dir=export_dir,
        )
        report = await orch.run()

        assert report.events_processed > 0
        # Zero per-tick SQLite summary queries! Only a single final aggregation during shutdown.
        assert "during_ticks" not in call_phases, f"{label} called get_daily_summary during tick loop!"
        assert call_phases == ["shutdown"]
        if fast_eval:
            assert blocked_db_writes == []
            assert report.csv_export_path is None
            assert not export_dir.exists() or not list(export_dir.glob("*.csv"))
        else:
            assert len(blocked_db_writes) > 0


@pytest.mark.asyncio
async def test_fast_eval_memory_replay_matches_standard_replay_100_percent(tmp_path: Path) -> None:
    """`fast_eval=True` (:memory: + streaming) MUST match standard file-DB replay 100% on trades, PnL & blocks."""
    from tape_pilot.config import BotMode, LLMProviderType
    from tape_pilot.llm_agent.client import MockLLMClient
    from tape_pilot.main import TradingOrchestrator

    generated = generate_default_replay_files(tmp_path / "scenarios")
    sample_file = generated["all"]
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")

    async def _run(fast_eval: bool, db_path: Path, export_dir: Path) -> tuple[Any, dict[str, int]]:
        settings = AppSettings(
            _env_file=None,
            bot_mode=BotMode.REPLAY,
            llm_provider=LLMProviderType.MOCK,
            sqlite_db_path=db_path,
            replay_file_path=sample_file,
            replay_speed=0.0,
            dashboard_enabled=False,
        )
        orch = TradingOrchestrator(
            settings=settings,
            strategy=strategy,
            llm_provider=MockLLMClient(timeout_seconds=strategy.llm.timeout_seconds),
            enable_dashboard=False,
            fast_eval=fast_eval,
            replay_file_path=sample_file,
            replay_speed=0.0,
            export_dir=export_dir,
        )
        rep = await orch.run()
        return rep, dict(orch._block_counts)

    std_report, std_blocks = await _run(False, tmp_path / "std.db", tmp_path / "std_exports")
    fast_report, fast_blocks = await _run(True, Path(":memory:"), tmp_path / "fast_exports")

    assert fast_report.events_processed == std_report.events_processed
    assert fast_report.summary.trade_count == std_report.summary.trade_count
    assert fast_report.summary.win_count == std_report.summary.win_count
    assert fast_report.summary.loss_count == std_report.summary.loss_count
    assert fast_report.summary.total_realized_pnl_krw == pytest.approx(
        std_report.summary.total_realized_pnl_krw, abs=1e-6
    )
    assert len(fast_report.closed_positions) == len(std_report.closed_positions)

    def _normalize_positions(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [
            (
                r["symbol"],
                r["entry_price"],
                r["exit_price"],
                r["qty"],
                r["exit_reason"],
                round(float(r["realized_pnl_krw"]), 4),
            )
            for r in rows
        ]

    assert _normalize_positions(fast_report.closed_positions) == _normalize_positions(
        std_report.closed_positions
    )
    assert fast_blocks == std_blocks
    assert std_report.csv_export_path is not None and std_report.csv_export_path.exists()
    assert fast_report.csv_export_path is None


def test_discover_excludes_after_hours_and_respects_max_files(tmp_path: Path) -> None:
    """Regular-hours filter excludes after-hours recordings (e.g. 16:01 KST) while keeping 08:45->09:05 sessions."""
    from tape_pilot.optimizer.evaluator import is_regular_hours_recording
    from tape_pilot.replay.feed import ReplayFeed

    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()

    def _write_events(path: Path, timestamps_kst: list[str], *, gz: bool = False) -> None:
        payload = "\n".join(
            json.dumps(
                {
                    "ts": ts,
                    "type": "0B",
                    "item": "005930",
                    "values": {"10": "+70000", "15": "+10", "13": "100", "14": "7", "228": "110.0"},
                }
            )
            for ts in timestamps_kst
        ) + "\n"
        if gz:
            with gzip.open(path, "wt", encoding="utf-8") as fp:
                fp.write(payload)
        else:
            path.write_text(payload, encoding="utf-8")

    # 1. Normal regular-hours session (09:05 KST) -> KEEP
    f_reg1 = replay_dir / "tape_20261221_090500.jsonl"
    _write_events(f_reg1, ["2026-12-21T09:05:00+09:00", "2026-12-21T09:06:00+09:00"])

    # 2. Daemon started at 08:45 KST, streams into 09:05 KST regular hours -> KEEP
    f_reg2 = replay_dir / "tape_20261222_084500.jsonl"
    _write_events(f_reg2, ["2026-12-22T08:50:00+09:00", "2026-12-22T09:05:00+09:00"])

    # 3. Compressed regular-hours recording (.jsonl.gz) -> KEEP
    f_reg3 = replay_dir / "tape_20261223_091000.jsonl.gz"
    _write_events(f_reg3, ["2026-12-23T09:10:00+09:00", "2026-12-23T10:00:00+09:00"], gz=True)

    # 4. After-hours filename (16:01:48 KST, exact Lightsail real_readonly case) -> EXCLUDE
    f_after1 = replay_dir / "tape_20261224_160148.jsonl"
    _write_events(f_after1, ["2026-12-24T16:01:48+09:00", "2026-12-24T16:05:00+09:00"])

    # 5. Filename looks in-hours (15:00), but ALL contained events are 16:05+ KST -> EXCLUDE
    f_after2 = replay_dir / "tape_20261224_150000.jsonl"
    _write_events(f_after2, ["2026-12-24T16:05:00+09:00", "2026-12-24T16:10:00+09:00"])

    assert is_regular_hours_recording(f_reg1) is True
    assert is_regular_hours_recording(f_reg2) is True
    assert is_regular_hours_recording(f_reg3) is True
    assert is_regular_hours_recording(f_after1) is False
    assert is_regular_hours_recording(f_after2) is False

    excluded: list[str] = []
    regular = discover_replay_files(replay_dir, regular_hours_only=True, excluded_out=excluded)
    assert [p.name for p in regular] == [
        "tape_20261221_090500.jsonl",
        "tape_20261222_084500.jsonl",
        "tape_20261223_091000.jsonl.gz",
    ]
    assert set(excluded) == {"tape_20261224_160148.jsonl", "tape_20261224_150000.jsonl"}

    # Opt-out (`regular_hours_only=False`) includes all 5 files
    all_files = discover_replay_files(replay_dir, regular_hours_only=False)
    assert len(all_files) == 5

    # `--max-files 2` picks ONLY the 2 most recent regular-hours files
    capped = discover_replay_files(replay_dir, regular_hours_only=True, max_files=2)
    assert [p.name for p in capped] == [
        "tape_20261222_084500.jsonl",
        "tape_20261223_091000.jsonl.gz",
    ]

    # Verify event-level KST filtering drops 08:50 & 16:05 ticks while keeping 09:00 & 15:30 ticks
    mixed_file = tmp_path / "mixed.jsonl"
    _write_events(
        mixed_file,
        [
            "2026-12-24T08:50:00+09:00",
            "2026-12-24T09:00:00+09:00",
            "2026-12-24T15:30:00+09:00",
            "2026-12-24T16:01:48+09:00",
        ],
    )
    filtered_feed = ReplayFeed.from_jsonl(mixed_file, regular_hours_only=True)
    unfiltered_feed = ReplayFeed.from_jsonl(mixed_file, regular_hours_only=False)
    assert len(filtered_feed.items) == 2
    assert len(unfiltered_feed.items) == 4


@pytest.mark.asyncio
async def test_eod_cli_max_files_and_flushed_step_progress_output(tmp_path: Path) -> None:
    """Verify `--max-files`, `--include-after-hours` CLI flags and live `[1/4]`..`[4/4]` progress output."""
    import sys

    spec = importlib.util.spec_from_file_location(
        "run_eod_optimizer_pr10", REPO_ROOT / "scripts" / "run_eod_optimizer.py"
    )
    assert spec and spec.loader
    cli_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cli_mod
    spec.loader.exec_module(cli_mod)

    args = cli_mod.build_arg_parser().parse_args(["--max-files", "2", "--include-after-hours"])
    assert args.max_files == 2
    assert args.include_after_hours is True

    default_args = cli_mod.build_arg_parser().parse_args([])
    assert default_args.max_files == 0
    assert default_args.include_after_hours is False

    db_path = tmp_path / "eod_progress.db"
    _seed_sample_sqlite_db(db_path)

    replay_dir = tmp_path / "replays"
    generated = generate_default_replay_files(replay_dir)
    sample_text = generated["all"].read_text(encoding="utf-8")
    # 3 regular-hours recordings + 1 after-hours recording
    (replay_dir / "tape_20261221_090500.jsonl").write_text(sample_text, encoding="utf-8")
    (replay_dir / "tape_20261222_090500.jsonl").write_text(sample_text, encoding="utf-8")
    (replay_dir / "tape_20261223_090500.jsonl").write_text(sample_text, encoding="utf-8")
    (replay_dir / "tape_20261224_160148.jsonl").write_text(
        json.dumps({"ts": "2026-12-24T16:01:48+09:00", "type": "0B", "item": "005930", "values": {"10": "+70000"}})
        + "\n",
        encoding="utf-8",
    )

    progress_buf = io.StringIO()
    out_buf = io.StringIO()
    res = await cli_mod.run_eod_pipeline(
        db_path=db_path,
        strategy_config_path=REPO_ROOT / "config" / "strategy.yaml",
        replay_dir=replay_dir,
        report_dir=tmp_path / "reports",
        regression_file=generated["all"],
        provider="mock",
        regular_hours_only=True,
        max_files=2,
        dry_run=True,
        settings=AppSettings(_env_file=None),
        out=out_buf,
        progress_out=progress_buf,
    )

    # After-hours file excluded + `--max-files 2` kept only the 2 latest regular files
    assert res.evaluation.split.total_source_files == 2
    assert res.evaluation.split.excluded_after_hours_files == ["tape_20261224_160148.jsonl"]
    assert [Path(p).name for p in res.evaluation.split.train_files] == ["tape_20261222_090500.jsonl"]
    assert [Path(p).name for p in res.evaluation.split.val_files] == ["tape_20261223_090500.jsonl"]

    progress_text = progress_buf.getvalue()
    assert "[1/4] SQLite 진단 분석 완료" in progress_text
    assert "[2/4] LLM 개선안 제안 중" in progress_text
    assert "[2/4] LLM 개선안 제안 완료" in progress_text
    assert "tape_20261224_160148.jsonl" in progress_text
    assert "[3/4]   Baseline 완료" in progress_text
    assert "[3/4]   Candidate 1/" in progress_text
    assert "[4/4] 최종 판정:" in progress_text

