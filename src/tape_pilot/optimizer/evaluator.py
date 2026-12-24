"""Multi-replay Train/Validation A/B evaluator and AcceptanceGate for EOD self-improvement.

- Discovers real production recordings (`tape_*.jsonl`, `tape_*.jsonl.gz`), excluding
  synthetic `sample_*` and `scenario_*` files.
- Splits chronologically 70% Train / 30% Validation (by file count when >= 2 files,
  or by event timestamp when exactly 1 file exists).
- Runs deterministic offline replay (`LLM_PROVIDER=mock`, `speed=max`) for baseline
  and each validated candidate, plus mandatory `sample_all_scenarios.jsonl` regression gate.
- Applies strict `AcceptanceGate` to prevent overfitting (`NO_CHANGE` if none pass).
"""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from tape_pilot.config import AppSettings, BotMode, LLMProviderType, StrategyConfig
from tape_pilot.llm_agent.client import MockLLMClient
from tape_pilot.main import TradingOrchestrator
from tape_pilot.market_data.recorder import open_jsonl_text
from tape_pilot.optimizer.proposer import ValidatedCandidate
from tape_pilot.replay.scenarios import generate_default_replay_files

DEFAULT_REGRESSION_REPLAY = Path("data/replays/sample_all_scenarios.jsonl")
_EXCLUDED_PREFIXES = ("sample_", "scenario_")


class SplitMetrics(BaseModel):
    """Aggregated deterministic replay metrics over a Train or Validation split."""

    net_pnl_krw: float = 0.0
    gross_pnl_krw: float = 0.0
    win_rate_pct: float = 0.0
    trade_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    profit_factor: float | None = None
    max_drawdown_pct: float = 0.0
    file_count: int = 0
    event_count: int = 0


class TrainValSplit(BaseModel):
    """Describes the chronological Train/Validation dataset split."""

    mode: str  # "multi_file" | "single_file_time" | "empty"
    train_ratio: float = 0.70
    total_source_files: int = 0
    train_files: list[str] = Field(default_factory=list)
    val_files: list[str] = Field(default_factory=list)
    split_cutoff_iso: str | None = None


class CandidateEvaluation(BaseModel):
    """Full A/B evaluation result for one validated candidate vs baseline."""

    name: str
    hypothesis: str
    expected_effect: str
    parameter_patch: dict[str, int | float]
    train: SplitMetrics
    val: SplitMetrics
    regression_passed: bool
    regression_detail: str = ""
    passed_gate: bool = False
    gate_reasons: list[str] = Field(default_factory=list)
    val_pnl_delta_krw: float = 0.0
    train_pnl_delta_krw: float = 0.0
    val_mdd_delta_pct: float = 0.0


class EvaluationReport(BaseModel):
    """Complete Train/Val A/B evaluation summary across baseline and all candidates."""

    verdict: str  # "CANDIDATE_SELECTED" | "NO_CHANGE"
    verdict_reason: str
    split: TrainValSplit
    baseline_train: SplitMetrics = Field(default_factory=SplitMetrics)
    baseline_val: SplitMetrics = Field(default_factory=SplitMetrics)
    baseline_regression_passed: bool = True
    baseline_regression_detail: str = ""
    candidates: list[CandidateEvaluation] = Field(default_factory=list)
    winner_name: str | None = None


class AcceptanceGate(BaseModel):
    """Strict anti-overfitting acceptance criteria for promoting a candidate to PR."""

    min_val_improvement_krw: float = Field(default=0.0, ge=0.0)
    max_val_mdd_worsening_pct: float = Field(default=0.0, ge=0.0)
    require_train_non_degradation: bool = True
    require_regression_pass: bool = True

    def judge(
        self,
        *,
        baseline_train: SplitMetrics,
        baseline_val: SplitMetrics,
        cand_train: SplitMetrics,
        cand_val: SplitMetrics,
        regression_passed: bool,
    ) -> tuple[bool, list[str]]:
        """Return `(passed, reasons)` comparing candidate against baseline."""
        failures: list[str] = []

        if self.require_regression_pass and not regression_passed:
            failures.append("regression_gate_failed")

        val_delta = round(cand_val.net_pnl_krw - baseline_val.net_pnl_krw, 2)
        if val_delta <= self.min_val_improvement_krw + 1e-9:
            failures.append(
                f"val_net_pnl_not_improved(cand={cand_val.net_pnl_krw:+,.0f} <= "
                f"base={baseline_val.net_pnl_krw:+,.0f} + min={self.min_val_improvement_krw:,.0f})"
            )

        train_delta = round(cand_train.net_pnl_krw - baseline_train.net_pnl_krw, 2)
        if self.require_train_non_degradation and train_delta < -1e-9:
            failures.append(
                f"train_net_pnl_degraded(cand={cand_train.net_pnl_krw:+,.0f} < "
                f"base={baseline_train.net_pnl_krw:+,.0f})"
            )

        mdd_delta = round(cand_val.max_drawdown_pct - baseline_val.max_drawdown_pct, 4)
        if mdd_delta > self.max_val_mdd_worsening_pct + 1e-9:
            failures.append(
                f"val_mdd_worsened(cand={cand_val.max_drawdown_pct:.2f}% > "
                f"base={baseline_val.max_drawdown_pct:.2f}% + tol={self.max_val_mdd_worsening_pct:.2f}%)"
            )

        if failures:
            return False, failures
        return True, [
            f"val_pnl_improved({val_delta:+,.0f}원)",
            f"train_pnl_delta({train_delta:+,.0f}원)",
            f"val_mdd_delta({mdd_delta:+.2f}%p)",
        ]


def _base_recording_stem(path: Path) -> str:
    name = path.name
    if name.endswith(".jsonl.gz"):
        return name[: -len(".jsonl.gz")]
    if name.endswith(".jsonl"):
        return name[: -len(".jsonl")]
    return path.stem


def discover_replay_files(replay_dir: Path | str) -> list[Path]:
    """Discover production `tape_*.jsonl` / `tape_*.jsonl.gz` files in chronological order.

    Explicitly excludes synthetic `sample_*` and `scenario_*` files. Deduplicates when
    both `.jsonl` and `.jsonl.gz` exist for the same recording stem (preferring `.jsonl.gz`).
    """
    directory = Path(replay_dir)
    if not directory.exists() or not directory.is_dir():
        return []

    by_stem: dict[str, Path] = {}
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        name = entry.name
        lower = name.lower()
        if any(lower.startswith(prefix) for prefix in _EXCLUDED_PREFIXES):
            continue
        if not lower.startswith("tape_"):
            continue
        if not (lower.endswith(".jsonl") or lower.endswith(".jsonl.gz")):
            continue
        stem = _base_recording_stem(entry)
        existing = by_stem.get(stem)
        if existing is None or lower.endswith(".jsonl.gz"):
            by_stem[stem] = entry

    return [by_stem[stem] for stem in sorted(by_stem.keys())]


def _extract_line_timestamp(raw_line: str) -> tuple[datetime | None, dict[str, Any] | None]:
    stripped = raw_line.strip()
    if not stripped:
        return None, None
    try:
        obj = json.loads(stripped)
    except ValueError:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    ts_raw = obj.get("ts") or obj.get("timestamp")
    if isinstance(ts_raw, str):
        text = ts_raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt, obj
        except ValueError:
            pass
    return datetime.min.replace(tzinfo=UTC), obj


def split_train_val(
    replay_files: list[Path],
    *,
    work_dir: Path,
    train_ratio: float = 0.70,
) -> tuple[TrainValSplit, list[Path], list[Path]]:
    """Split recording files chronologically into Train (70%) and Validation (30%).

    - >= 2 files: chronological file-level split.
    - == 1 file: chronological event-timestamp 70/30 split into temp JSONL slices inside `work_dir`.
    - 0 files: returns empty split.
    """
    if not replay_files:
        return (
            TrainValSplit(mode="empty", train_ratio=train_ratio, total_source_files=0),
            [],
            [],
        )

    if len(replay_files) >= 2:
        n = len(replay_files)
        train_count = max(1, min(n - 1, int(n * train_ratio + 0.5)))
        train_paths = list(replay_files[:train_count])
        val_paths = list(replay_files[train_count:])
        split = TrainValSplit(
            mode="multi_file",
            train_ratio=train_ratio,
            total_source_files=n,
            train_files=[str(p) for p in train_paths],
            val_files=[str(p) for p in val_paths],
        )
        return split, train_paths, val_paths

    # Single-file event-timestamp 70/30 split
    single_path = replay_files[0]
    parsed_rows: list[tuple[datetime, str, dict[str, Any]]] = []
    with open_jsonl_text(single_path) as fp:
        for line in fp:
            ts, obj = _extract_line_timestamp(line)
            if ts is not None and obj is not None:
                parsed_rows.append((ts, line.rstrip("\r\n"), obj))

    if len(parsed_rows) < 2:
        return (
            TrainValSplit(
                mode="empty",
                train_ratio=train_ratio,
                total_source_files=1,
            ),
            [],
            [],
        )

    parsed_rows.sort(key=lambda item: item[0])
    t_min = parsed_rows[0][0]
    t_max = parsed_rows[-1][0]
    span_sec = (t_max - t_min).total_seconds()

    cutoff_dt: datetime
    if span_sec > 0.0:
        cutoff_dt = t_min + (t_max - t_min) * train_ratio
        train_rows = [r for r in parsed_rows if r[0] <= cutoff_dt]
        val_rows = [r for r in parsed_rows if r[0] > cutoff_dt]
        if not train_rows or not val_rows:
            idx = max(1, min(len(parsed_rows) - 1, int(len(parsed_rows) * train_ratio)))
            train_rows = parsed_rows[:idx]
            val_rows = parsed_rows[idx:]
            cutoff_dt = train_rows[-1][0]
    else:
        idx = max(1, min(len(parsed_rows) - 1, int(len(parsed_rows) * train_ratio)))
        train_rows = parsed_rows[:idx]
        val_rows = parsed_rows[idx:]
        cutoff_dt = train_rows[-1][0]

    # Carry over active condition-search symbols from Train into Val if Val does not re-emit them
    active_conditions: dict[str, dict[str, Any]] = {}
    for _, _, obj in train_rows:
        ev_type = str(obj.get("type", "")).strip().upper()
        if ev_type in ("02", "CONDITION"):
            sym = str(obj.get("item") or obj.get("symbol") or "").strip()
            action = str(obj.get("action", "I")).strip().upper()
            if not sym:
                continue
            if action == "D":
                active_conditions.pop(sym, None)
            else:
                active_conditions[sym] = obj

    val_cond_symbols = {
        str(obj.get("item") or obj.get("symbol") or "").strip()
        for _, _, obj in val_rows
        if str(obj.get("type", "")).strip().upper() in ("02", "CONDITION")
    }
    carryover_lines: list[str] = []
    val_start_iso = val_rows[0][0].isoformat()
    for sym, cond_obj in active_conditions.items():
        if sym not in val_cond_symbols:
            carried = dict(cond_obj)
            carried["ts"] = val_start_iso
            carried["action"] = "SNAPSHOT"
            carried["is_initial"] = True
            carryover_lines.append(json.dumps(carried, ensure_ascii=False))

    work_dir.mkdir(parents=True, exist_ok=True)
    train_slice = work_dir / f"{_base_recording_stem(single_path)}_train.jsonl"
    val_slice = work_dir / f"{_base_recording_stem(single_path)}_val.jsonl"

    train_slice.write_text("\n".join(r[1] for r in train_rows) + "\n", encoding="utf-8")
    val_slice.write_text(
        "\n".join(carryover_lines + [r[1] for r in val_rows]) + "\n",
        encoding="utf-8",
    )

    split = TrainValSplit(
        mode="single_file_time",
        train_ratio=train_ratio,
        total_source_files=1,
        train_files=[str(train_slice)],
        val_files=[str(val_slice)],
        split_cutoff_iso=cutoff_dt.isoformat(),
    )
    return split, [train_slice], [val_slice]


def _aggregate_split_metrics(
    closed_positions: list[dict[str, Any]],
    *,
    initial_cash_krw: int,
    file_count: int,
    event_count: int,
) -> SplitMetrics:
    trade_count = len(closed_positions)
    if trade_count == 0:
        return SplitMetrics(file_count=file_count, event_count=event_count)

    ordered = sorted(
        closed_positions,
        key=lambda row: str(row.get("closed_at") or row.get("opened_at") or ""),
    )

    wins = 0
    gross_total = 0.0
    net_total = 0.0
    net_win_sum = 0.0
    net_loss_sum = 0.0

    equity = float(initial_cash_krw)
    peak = equity
    max_dd_pct = 0.0

    for row in ordered:
        entry_px = float(row.get("entry_price") or 0.0)
        exit_px = float(row.get("exit_price") if row.get("exit_price") is not None else entry_px)
        qty = int(row.get("qty") or 0)
        gross = (exit_px - entry_px) * qty
        net = float(row["realized_pnl_krw"]) if row.get("realized_pnl_krw") is not None else gross

        gross_total += gross
        net_total += net
        if net > 0.0:
            wins += 1
            net_win_sum += net
        elif net < 0.0:
            net_loss_sum += abs(net)

        equity += net
        if equity > peak:
            peak = equity
        if peak > 0.0:
            dd_pct = max(0.0, ((peak - equity) / peak) * 100.0)
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

    losses = trade_count - wins
    win_rate = round((wins / trade_count) * 100.0, 2)
    profit_factor: float | None
    if net_loss_sum > 0.0:
        profit_factor = round(net_win_sum / net_loss_sum, 3)
    elif net_win_sum > 0.0:
        profit_factor = None
    else:
        profit_factor = 0.0

    return SplitMetrics(
        net_pnl_krw=round(net_total, 2),
        gross_pnl_krw=round(gross_total, 2),
        win_rate_pct=win_rate,
        trade_count=trade_count,
        win_count=wins,
        loss_count=losses,
        profit_factor=profit_factor,
        max_drawdown_pct=round(max_dd_pct, 4),
        file_count=file_count,
        event_count=event_count,
    )


async def _run_single_replay(
    strategy: StrategyConfig,
    replay_file: Path,
    *,
    work_dir: Path,
    run_tag: str,
) -> tuple[int, list[dict[str, Any]]]:
    db_path = work_dir / f"{run_tag}.db"
    export_dir = work_dir / f"{run_tag}_exports"
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.REPLAY,
        llm_provider=LLMProviderType.MOCK,
        sqlite_db_path=db_path,
        replay_file_path=replay_file,
        replay_speed=0.0,
        dashboard_enabled=False,
    )
    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        llm_provider=MockLLMClient(timeout_seconds=strategy.llm.timeout_seconds),
        enable_dashboard=False,
        replay_file_path=replay_file,
        replay_speed=0.0,
        export_dir=export_dir,
    )
    report = await orch.run()
    return report.events_processed, report.closed_positions


async def evaluate_strategy_on_files(
    strategy: StrategyConfig,
    files: list[Path],
    *,
    work_dir: Path,
    label: str,
) -> SplitMetrics:
    """Run deterministic offline mock replay across all `files` and aggregate SplitMetrics."""
    if not files:
        return SplitMetrics()

    all_closed: list[dict[str, Any]] = []
    total_events = 0
    for idx, fpath in enumerate(files):
        events, closed = await _run_single_replay(
            strategy,
            fpath,
            work_dir=work_dir,
            run_tag=f"{label}_{idx}",
        )
        total_events += events
        all_closed.extend(closed)

    return _aggregate_split_metrics(
        all_closed,
        initial_cash_krw=strategy.execution.initial_paper_cash_krw,
        file_count=len(files),
        event_count=total_events,
    )


async def run_regression_gate(
    strategy: StrategyConfig,
    *,
    regression_file: Path = DEFAULT_REGRESSION_REPLAY,
    work_dir: Path,
    label: str,
) -> tuple[bool, str]:
    """Verify mandatory synthetic regression scenarios (`sample_all_scenarios.jsonl`) pass."""
    target = regression_file
    if not target.exists():
        generated = generate_default_replay_files(work_dir / "generated_scenarios")
        target = generated["all"]

    try:
        events, closed = await _run_single_replay(
            strategy,
            target,
            work_dir=work_dir,
            run_tag=f"reg_{label}",
        )
    except Exception as exc:
        return False, f"regression_exception:{exc}"

    if events <= 0:
        return False, "regression_zero_events"
    if len(closed) < 1:
        return False, "regression_zero_trades"
    if any(str(row.get("symbol") or "") == "000660" for row in closed):
        return False, "regression_fake_wash_000660_traded"
    return True, f"ok(events={events}, trades={len(closed)}, wash_000660_blocked=True)"


async def evaluate_candidates(
    *,
    baseline_strategy: StrategyConfig,
    validated_candidates: list[ValidatedCandidate],
    replay_dir: Path | str,
    regression_file: Path = DEFAULT_REGRESSION_REPLAY,
    gate: AcceptanceGate | None = None,
    train_ratio: float = 0.70,
    explicit_replay_files: list[Path] | None = None,
) -> EvaluationReport:
    """Run Baseline vs Candidate Train/Val A/B replays and decide winner or NO_CHANGE."""
    active_gate = gate or AcceptanceGate()
    accepted_candidates = [
        vc for vc in validated_candidates if vc.accepted and vc.patched_strategy is not None
    ]

    with tempfile.TemporaryDirectory(prefix="tape_pilot_eval_") as tmp_str:
        work_dir = Path(tmp_str)
        replay_files = (
            list(explicit_replay_files)
            if explicit_replay_files is not None
            else discover_replay_files(replay_dir)
        )
        split, train_paths, val_paths = split_train_val(
            replay_files,
            work_dir=work_dir / "slices",
            train_ratio=train_ratio,
        )

        base_reg_ok, base_reg_detail = await run_regression_gate(
            baseline_strategy,
            regression_file=regression_file,
            work_dir=work_dir,
            label="baseline",
        )

        if split.mode == "empty" or not train_paths or not val_paths:
            return EvaluationReport(
                verdict="NO_CHANGE",
                verdict_reason="no_production_replay_files_for_train_val_split",
                split=split,
                baseline_regression_passed=base_reg_ok,
                baseline_regression_detail=base_reg_detail,
            )

        baseline_train = await evaluate_strategy_on_files(
            baseline_strategy,
            train_paths,
            work_dir=work_dir,
            label="base_train",
        )
        baseline_val = await evaluate_strategy_on_files(
            baseline_strategy,
            val_paths,
            work_dir=work_dir,
            label="base_val",
        )

        if not accepted_candidates:
            return EvaluationReport(
                verdict="NO_CHANGE",
                verdict_reason="no_valid_candidates_after_hard_bound_validation",
                split=split,
                baseline_train=baseline_train,
                baseline_val=baseline_val,
                baseline_regression_passed=base_reg_ok,
                baseline_regression_detail=base_reg_detail,
            )

        evaluations: list[CandidateEvaluation] = []
        for idx, vc in enumerate(accepted_candidates):
            assert vc.patched_strategy is not None
            cand_reg_ok, cand_reg_detail = await run_regression_gate(
                vc.patched_strategy,
                regression_file=regression_file,
                work_dir=work_dir,
                label=f"cand_{idx}",
            )
            cand_train = await evaluate_strategy_on_files(
                vc.patched_strategy,
                train_paths,
                work_dir=work_dir,
                label=f"cand_{idx}_train",
            )
            cand_val = await evaluate_strategy_on_files(
                vc.patched_strategy,
                val_paths,
                work_dir=work_dir,
                label=f"cand_{idx}_val",
            )
            passed, reasons = active_gate.judge(
                baseline_train=baseline_train,
                baseline_val=baseline_val,
                cand_train=cand_train,
                cand_val=cand_val,
                regression_passed=cand_reg_ok,
            )
            evaluations.append(
                CandidateEvaluation(
                    name=vc.candidate.name,
                    hypothesis=vc.candidate.hypothesis,
                    expected_effect=vc.candidate.expected_effect,
                    parameter_patch=dict(vc.normalized_patch),
                    train=cand_train,
                    val=cand_val,
                    regression_passed=cand_reg_ok,
                    regression_detail=cand_reg_detail,
                    passed_gate=passed,
                    gate_reasons=reasons,
                    val_pnl_delta_krw=round(cand_val.net_pnl_krw - baseline_val.net_pnl_krw, 2),
                    train_pnl_delta_krw=round(cand_train.net_pnl_krw - baseline_train.net_pnl_krw, 2),
                    val_mdd_delta_pct=round(
                        cand_val.max_drawdown_pct - baseline_val.max_drawdown_pct, 4
                    ),
                )
            )

        passing = [ev for ev in evaluations if ev.passed_gate]
        if not passing:
            return EvaluationReport(
                verdict="NO_CHANGE",
                verdict_reason="all_candidates_rejected_by_acceptance_gate",
                split=split,
                baseline_train=baseline_train,
                baseline_val=baseline_val,
                baseline_regression_passed=base_reg_ok,
                baseline_regression_detail=base_reg_detail,
                candidates=evaluations,
                winner_name=None,
            )

        passing.sort(
            key=lambda ev: (
                ev.val_pnl_delta_krw,
                -ev.val.max_drawdown_pct,
                ev.train_pnl_delta_krw,
            ),
            reverse=True,
        )
        winner = passing[0]
        return EvaluationReport(
            verdict="CANDIDATE_SELECTED",
            verdict_reason=(
                f"winner={winner.name} (val_delta={winner.val_pnl_delta_krw:+,.0f}원, "
                f"train_delta={winner.train_pnl_delta_krw:+,.0f}원, "
                f"val_mdd={winner.val.max_drawdown_pct:.2f}%)"
            ),
            split=split,
            baseline_train=baseline_train,
            baseline_val=baseline_val,
            baseline_regression_passed=base_reg_ok,
            baseline_regression_detail=base_reg_detail,
            candidates=evaluations,
            winner_name=winner.name,
        )
