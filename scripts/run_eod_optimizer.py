#!/usr/bin/env python3
"""EOD AI Self-Improvement Pipeline CLI (`scripts/run_eod_optimizer.py`).

Pipeline:
  1. Analyze SQLite (`positions`, `llm_decisions`, `blocked_signals`) over lookback trading days
  2. Ask reasoning LLM (`gemini-4-neon` or `mock`) for 1~3 candidate parameter patches
  3. Enforce `TUNABLE_PARAM_BOUNDS` whitelist & cost-defense invariants
  4. Evaluate Baseline vs Candidates across chronological 70% Train / 30% Validation replays
     plus mandatory `sample_all_scenarios.jsonl` regression gate
  5. Save Markdown report to `data/reports/eod_YYYYMMDD_HHMM.md` and print to stdout
  6. Only when `--create-pr` is explicitly passed AND a candidate passes `AcceptanceGate`:
     apply patch in an isolated git worktree (`auto-tune/YYYYMMDD-HHMM`), run `ruff` + `pytest`,
     push branch, and open a PR targeting `main` (NEVER pushes to `main`, NEVER auto-merges).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO

# Allow running directly as `python scripts/run_eod_optimizer.py` without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tape_pilot.config import AppSettings, load_strategy_config  # noqa: E402
from tape_pilot.optimizer.analyzer import DiagnosticReport, analyze_database  # noqa: E402
from tape_pilot.optimizer.evaluator import (  # noqa: E402
    DEFAULT_REGRESSION_REPLAY,
    AcceptanceGate,
    EvaluationReport,
    evaluate_candidates,
)
from tape_pilot.optimizer.pr_creator import (  # noqa: E402
    PRCreationResult,
    build_eod_report_payload,
    build_yaml_diff,
    create_tuning_pr,
    render_eod_markdown_report,
    save_eod_report,
    update_strategy_yaml_text,
)
from tape_pilot.optimizer.proposer import (  # noqa: E402
    BaseOptimizerProposer,
    ValidatedCandidate,
    create_optimizer_proposer,
    validate_candidates,
)

_KST = timezone(timedelta(hours=9))


@dataclass(slots=True)
class OptimizerRunResult:
    """Complete result returned by `run_eod_pipeline()` for CLI output and integration tests."""

    diagnostic: DiagnosticReport
    validated_candidates: list[ValidatedCandidate]
    evaluation: EvaluationReport
    markdown_report: str
    report_path: Path
    pr_result: PRCreationResult
    json_report_path: Path | None = None


async def run_eod_pipeline(
    *,
    db_path: Path | str,
    strategy_config_path: Path | str = Path("config/strategy.yaml"),
    replay_dir: Path | str = Path("data/replays"),
    report_dir: Path | str = Path("data/reports"),
    regression_file: Path | str = DEFAULT_REGRESSION_REPLAY,
    provider: str = "gemini",
    model: str | None = None,
    lookback_days: int | None = None,
    min_val_improvement_krw: float = 0.0,
    regular_hours_only: bool = True,
    max_files: int = 0,
    dry_run: bool = True,
    repo_root: Path | None = None,
    settings: AppSettings | None = None,
    proposer: BaseOptimizerProposer | None = None,
    out: TextIO = sys.stdout,
    progress_out: TextIO | None = None,
) -> OptimizerRunResult:
    """Execute the full EOD analysis -> proposal -> Train/Val A/B evaluation -> report/PR pipeline."""
    pipeline_started = time.perf_counter()
    p_stream = progress_out if progress_out is not None else out

    def _progress(msg: str) -> None:
        p_stream.write(msg + "\n")
        p_stream.flush()

    resolved_settings = settings or AppSettings()
    strategy_path = Path(strategy_config_path)
    baseline_strategy = load_strategy_config(strategy_path)
    root = repo_root or _REPO_ROOT

    # Step 1: Quantitative EOD SQLite analysis
    t1 = time.perf_counter()
    diagnostic = analyze_database(
        db_path,
        lookback_days=lookback_days,
        initial_equity_krw=baseline_strategy.execution.initial_paper_cash_krw,
    )
    t1_elapsed = time.perf_counter() - t1
    _progress(
        f"[1/4] SQLite 진단 분석 완료 "
        f"(거래 {diagnostic.total_trades}건, 차단 {diagnostic.blocked_signals_total}건, {t1_elapsed:.2f}s)"
    )

    # Step 2: Reasoning LLM proposal (or injected mock proposer) + hard-bound validation
    active_proposer = proposer or create_optimizer_proposer(
        provider=provider,
        settings=resolved_settings,
        strategy=baseline_strategy,
        model=model,
    )
    owned_proposer = proposer is None
    _progress(
        f"[2/4] LLM 개선안 제안 중 (provider={active_proposer.provider_name}, model={active_proposer.model})..."
    )
    t2 = time.perf_counter()
    try:
        proposal_batch = await active_proposer.propose(diagnostic, baseline_strategy)
    finally:
        if owned_proposer:
            await active_proposer.close()

    validated = validate_candidates(proposal_batch.candidates, baseline_strategy)
    accepted_count = sum(1 for vc in validated if vc.accepted)
    t2_elapsed = time.perf_counter() - t2
    _progress(
        f"[2/4] LLM 개선안 제안 완료 -> 후보 {len(proposal_batch.candidates)}건 생성 "
        f"(하드바운드 통과 {accepted_count}건, {t2_elapsed:.1f}s)"
    )

    # Step 3: Chronological Train 70% / Val 30% A/B evaluation + regression gate (fast_eval + :memory:)
    gate = AcceptanceGate(min_val_improvement_krw=max(0.0, min_val_improvement_krw))
    evaluation = await evaluate_candidates(
        baseline_strategy=baseline_strategy,
        validated_candidates=validated,
        replay_dir=replay_dir,
        regression_file=Path(regression_file),
        gate=gate,
        regular_hours_only=regular_hours_only,
        max_files=max(0, max_files),
        progress_callback=_progress,
    )

    # Compute strategy.yaml diff for every hard-bound-accepted candidate (for Tab 2 diff viewer)
    candidate_diffs: dict[str, str] = {}
    if strategy_path.exists():
        orig_yaml = strategy_path.read_text(encoding="utf-8")
        for vc in validated:
            if vc.accepted and vc.normalized_patch:
                patched_yaml = update_strategy_yaml_text(orig_yaml, vc.normalized_patch)
                candidate_diffs[vc.candidate.name] = build_yaml_diff(
                    orig_yaml, patched_yaml, filename=str(strategy_path)
                )

    winner_diff = ""
    if evaluation.verdict == "CANDIDATE_SELECTED" and evaluation.winner_name:
        winner_diff = candidate_diffs.get(evaluation.winner_name, "")

    # Step 4: Safe PR creation (ONLY when --create-pr is explicitly passed and winner passed gate) + Report
    if dry_run:
        pr_result = PRCreationResult(
            created=False,
            status="dry_run",
            diff=winner_diff,
            detail="Dry-run mode enabled; skipped git branch/PR creation.",
        )
    else:
        try:
            strategy_rel = strategy_path.resolve().relative_to(root.resolve())
        except ValueError:
            strategy_rel = Path("config/strategy.yaml")
        pr_result = create_tuning_pr(
            repo_root=root,
            strategy_rel_path=strategy_rel,
            diagnostic=diagnostic,
            evaluation=evaluation,
        )

    report_now_kst = datetime.now(_KST)
    report_id = f"eod_{report_now_kst.strftime('%Y%m%d_%H%M')}"
    proposer_label = f"{active_proposer.provider_name}/{active_proposer.model}"

    markdown = render_eod_markdown_report(
        diagnostic=diagnostic,
        proposal_summary=proposal_batch.summary,
        proposer_model=proposer_label,
        validated_candidates=validated,
        evaluation=evaluation,
        winner_diff=winner_diff,
        pr_result=pr_result,
    )
    structured_payload = build_eod_report_payload(
        report_id=report_id,
        generated_at_kst=report_now_kst,
        diagnostic=diagnostic,
        proposal_summary=proposal_batch.summary,
        proposer_model=proposer_label,
        validated_candidates=validated,
        evaluation=evaluation,
        candidate_diffs=candidate_diffs,
        winner_diff=winner_diff,
        pr_result=pr_result,
    )
    report_path = save_eod_report(
        markdown,
        report_dir=report_dir,
        now_kst=report_now_kst,
        structured_payload=structured_payload,
    )
    json_report_path = report_path.with_suffix(".json")

    verdict_display = "ACCEPTED" if evaluation.verdict == "CANDIDATE_SELECTED" else "NO_CHANGE"
    total_elapsed = time.perf_counter() - pipeline_started
    _progress(
        f"[4/4] 최종 판정: {verdict_display} ({evaluation.verdict_reason}) | "
        f"리포트: {report_path} (+ {json_report_path.name}) (총 소요 {total_elapsed:.1f}s)"
    )

    out.write("\n" + markdown + "\n")
    out.write(f"\n[EOD Optimizer] Report saved to: {report_path}\n")
    out.write(f"[EOD Optimizer] JSON saved to: {json_report_path}\n")
    out.flush()

    return OptimizerRunResult(
        diagnostic=diagnostic,
        validated_candidates=validated,
        evaluation=evaluation,
        markdown_report=markdown,
        report_path=report_path,
        pr_result=pr_result,
        json_report_path=json_report_path,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_eod_optimizer",
        description="Tape-Pilot EOD AI self-improvement analyzer, Train/Val A/B evaluator, and safe PR creator.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Analyze, evaluate, and save report without git/PR actions (default: true)",
    )
    mode_group.add_argument(
        "--create-pr",
        dest="dry_run",
        action="store_false",
        help="If a candidate passes Train/Val AcceptanceGate, verify ruff+pytest in a temp worktree and open a PR",
    )
    parser.add_argument(
        "--provider",
        choices=("mock", "gemini"),
        default="gemini",
        help="LLM proposal provider: gemini (default, uses gemini-4-neon) | mock (deterministic offline)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override optimizer model ID (default: EOD_OPTIMIZER_MODEL or gemini-4-neon)",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Path to SQLite database (default: SQLITE_DB_PATH from .env / data/tape_pilot.db)",
    )
    parser.add_argument(
        "--strategy-config",
        type=Path,
        default=Path("config/strategy.yaml"),
        help="Path to baseline strategy.yaml (default: config/strategy.yaml)",
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=Path("data/replays"),
        help="Directory containing production tape_*.jsonl[.gz] recordings (default: data/replays)",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("data/reports"),
        help="Output directory for eod_YYYYMMDD_HHMM.md reports (default: data/reports)",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Analyze most recent N trading days (default: all available dates)",
    )
    parser.add_argument(
        "--min-val-improvement-krw",
        type=float,
        default=0.0,
        help="Minimum required Validation net PnL improvement over baseline in KRW (default: 0)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Limit evaluation to most recent N production replay files (0 = unlimited, useful for fast smoke runs)",
    )
    parser.add_argument(
        "--include-after-hours",
        action="store_true",
        default=False,
        help="Include after-hours/non-regular recordings outside 09:00~15:30 KST (default: excluded)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    settings = AppSettings()
    db_path = args.db_path or settings.sqlite_db_path
    try:
        asyncio.run(
            run_eod_pipeline(
                db_path=db_path,
                strategy_config_path=args.strategy_config,
                replay_dir=args.replay_dir,
                report_dir=args.report_dir,
                provider=args.provider,
                model=args.model,
                lookback_days=args.lookback_days,
                min_val_improvement_krw=args.min_val_improvement_krw,
                regular_hours_only=not args.include_after_hours,
                max_files=max(0, args.max_files),
                dry_run=args.dry_run,
                settings=settings,
            )
        )
    except Exception as exc:
        sys.stderr.write(f"[EOD OPTIMIZER ERROR] {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
