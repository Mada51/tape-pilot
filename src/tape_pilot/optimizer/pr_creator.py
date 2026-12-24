"""Markdown report generator and safe, isolated GitHub PR creator for EOD auto-tuning.

Safety guarantees:
- NEVER commits or pushes directly to `main` / `master`.
- NEVER auto-merges any PR (human review & manual merge required).
- Mutates `config/strategy.yaml` ONLY inside a temporary `git worktree` on branch
  `auto-tune/YYYYMMDD-HHMM`, runs `ruff check` & `pytest` before pushing, and always
  cleans up the worktree so the production checkout remains untouched on `main`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from tape_pilot.optimizer.analyzer import BreakdownStats, DiagnosticReport
from tape_pilot.optimizer.evaluator import CandidateEvaluation, EvaluationReport, SplitMetrics
from tape_pilot.optimizer.proposer import (
    ValidatedCandidate,
    build_yaml_diff,
    update_strategy_yaml_text,
)

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))
_GITHUB_REMOTE_RE = re.compile(
    r"(?:https?://github\.com/|git@github\.com:)([^/]+)/([^/]+?)(?:\.git)?$"
)


@dataclass(slots=True)
class CommandResult:
    """Subprocess execution result abstraction (mockable in unit tests)."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


CommandRunner = Callable[[list[str], Path], CommandResult]
HttpPostFn = Callable[[str, dict[str, str], dict[str, Any]], tuple[int, dict[str, Any]]]


class PRCreationResult(BaseModel):
    """Structured outcome of the safe PR creation workflow."""

    created: bool = False
    status: str = "dry_run"
    branch: str | None = None
    pr_url: str | None = None
    method: str | None = None
    diff: str = ""
    detail: str = ""


def _default_run_cmd(args: list[str], cwd: Path) -> CommandResult:
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    return CommandResult(
        returncode=proc.returncode,
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
    )


def _default_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    with httpx.Client(timeout=20.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        try:
            data = resp.json()
        except ValueError:
            data = {"raw": resp.text[:400]}
        return resp.status_code, data if isinstance(data, dict) else {"data": data}


def _fmt_pf(pf: float | None) -> str:
    return "∞" if pf is None else f"{pf:.2f}"


def _fmt_breakdown_table(title: str, data: dict[str, BreakdownStats]) -> list[str]:
    lines = [f"### {title}", ""]
    if not data:
        lines.append("_데이터 없음_")
        lines.append("")
        return lines
    lines.append("| 구분 | 거래수 | 승률 | Gross 손익 | Net 손익 | 평균보유 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, st in data.items():
        lines.append(
            f"| `{key}` | {st.trade_count} | {st.win_rate_pct:.1f}% | "
            f"{st.gross_pnl_krw:+,.0f}원 | {st.net_pnl_krw:+,.0f}원 | {st.avg_hold_seconds:.1f}s |"
        )
    lines.append("")
    return lines


def _format_ab_table(evaluation: EvaluationReport) -> list[str]:
    def _row(label: str, split_name: str, m: SplitMetrics, gate_txt: str = "-") -> str:
        return (
            f"| {label} | {split_name} | {m.trade_count} | {m.win_rate_pct:.1f}% | "
            f"{m.net_pnl_krw:+,.0f}원 | {_fmt_pf(m.profit_factor)} | "
            f"{m.max_drawdown_pct:.2f}% | {gate_txt} |"
        )

    lines = [
        "| 모델 / 후보 | Split | 거래수 | 승률 | Net 손익 | PF | MDD | 판정 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        _row(
            "**Baseline**",
            "Train (70%)",
            evaluation.baseline_train,
            "PASS" if evaluation.baseline_regression_passed else "REG_FAIL",
        ),
        _row("**Baseline**", "Val (30%)", evaluation.baseline_val, "-"),
    ]
    for ev in evaluation.candidates:
        tag = f"**{ev.name}** (WINNER)" if ev.name == evaluation.winner_name else ev.name
        gate_txt = (
            "PASS"
            if ev.passed_gate
            else f"REJECT ({'; '.join(ev.gate_reasons[:2])})"
        )
        lines.append(_row(tag, "Train (70%)", ev.train, f"{ev.train_pnl_delta_krw:+,.0f}원"))
        lines.append(
            _row(
                tag,
                "Val (30%)",
                ev.val,
                f"{gate_txt} / Δ{ev.val_pnl_delta_krw:+,.0f}원",
            )
        )
    return lines


def render_eod_markdown_report(
    *,
    diagnostic: DiagnosticReport,
    proposal_summary: str,
    proposer_model: str,
    validated_candidates: list[ValidatedCandidate],
    evaluation: EvaluationReport,
    winner_diff: str = "",
    pr_result: PRCreationResult | None = None,
) -> str:
    """Render a comprehensive Korean Markdown EOD analysis & Train/Val A/B report."""
    kst_now = datetime.now(_KST).strftime("%Y-%m-%d %H:%M:%S KST")
    dates_str = (
        f"{diagnostic.trading_dates[0]} ~ {diagnostic.trading_dates[-1]} ({len(diagnostic.trading_dates)}거래일)"
        if diagnostic.trading_dates
        else "거래 기록 없음"
    )
    lines: list[str] = [
        f"# Tape-Pilot EOD 자가 개선 리포트 ({kst_now})",
        "",
        "## 1. 실행 요약",
        "",
        f"- **최종 판정**: `{evaluation.verdict}` ({evaluation.verdict_reason})",
        f"- **분석 기간**: {dates_str} (DB: `{diagnostic.db_path}`)",
        f"- **제안 모델**: `{proposer_model}`",
        f"- **리플레이 분할**: `{evaluation.split.mode}` (소스 파일 {evaluation.split.total_source_files}개, "
        f"Train {len(evaluation.split.train_files)}개 / Val {len(evaluation.split.val_files)}개)",
        f"- **회귀 테스트 (`sample_all_scenarios.jsonl`)**: "
        f"`{'PASS' if evaluation.baseline_regression_passed else 'FAIL'}` ({evaluation.baseline_regression_detail})",
    ]
    if pr_result is not None:
        lines.append(
            f"- **PR 상태**: `{pr_result.status}`"
            + (f" — {pr_result.pr_url}" if pr_result.pr_url else "")
        )
    lines.extend(
        [
            "",
            "## 2. EOD 정량 진단 (SQLite)",
            "",
            "| 지표 | 값 |",
            "|---|---:|",
            f"| 총 거래 수 | {diagnostic.total_trades}건 (승 {diagnostic.win_count} / 패 {diagnostic.loss_count}) |",
            f"| 승률 | {diagnostic.win_rate_pct:.2f}% |",
            f"| Gross 손익 (비용 차감 전) | {diagnostic.gross_pnl_krw:+,.0f}원 |",
            f"| Net 손익 (수수료·세금 차감 후) | {diagnostic.net_pnl_krw:+,.0f}원 |",
            f"| 총 왕복 거래비용 | {diagnostic.total_cost_krw:,.0f}원 (Gross+→Net- 전환 {diagnostic.gross_positive_net_negative_count}건) |",
            f"| 평균 보유시간 | {diagnostic.avg_hold_seconds:.1f}초 |",
            f"| Profit Factor | {_fmt_pf(diagnostic.profit_factor)} |",
            f"| 최대낙폭 (MDD) | {diagnostic.max_drawdown_pct:.2f}% ({diagnostic.max_drawdown_krw:,.0f}원) |",
            f"| LLM 호출 / 승인 / 폴백 | {diagnostic.total_decisions} / {diagnostic.approved_decisions} / {diagnostic.fallback_count} (평균 {diagnostic.avg_llm_latency_ms:.1f}ms) |",
            f"| Stage-1 차단 시그널 | {diagnostic.blocked_signals_total}건 |",
            "",
        ]
    )

    lines.extend(_fmt_breakdown_table("청산 사유별 (`exit_reason`)", diagnostic.by_exit_reason))
    lines.extend(_fmt_breakdown_table("진입 트리거별 (`trigger_type`)", diagnostic.by_trigger_type))
    lines.extend(_fmt_breakdown_table("탐지 소스별 (`detection_source`)", diagnostic.by_detection_source))
    lines.extend(_fmt_breakdown_table("시장 레짐별 (`market_regime`)", diagnostic.by_market_regime))
    lines.extend(_fmt_breakdown_table("3분봉 추세별 (`is_3m_uptrend`)", diagnostic.by_3m_uptrend))
    lines.extend(_fmt_breakdown_table("프로그램 5분 순매수 증감별 (`program_delta_5m_krw`)", diagnostic.by_program_delta_5m))

    lines.append("### 상위 손실 패턴")
    lines.append("")
    if diagnostic.top_loss_patterns:
        lines.append("| 청산사유 | 트리거 | 레짐 | 3m추세 | 건수 | Net 손실 | 평균보유 | 샘플종목 |")
        lines.append("|---|---|---|---|---:|---:|---:|---|")
        for lp in diagnostic.top_loss_patterns:
            syms = ", ".join(lp.sample_symbols) or "-"
            lines.append(
                f"| `{lp.exit_reason}` | `{lp.trigger_type}` | `{lp.market_regime}` | `{lp.trend_3m}` | "
                f"{lp.trade_count} | {lp.total_net_pnl_krw:+,.0f}원 | {lp.avg_hold_seconds:.1f}s | {syms} |"
            )
    else:
        lines.append("_손실 패턴 없음_")
    lines.append("")

    lines.append("### Stage-1 차단 시그널 상위 (`blocked_signals`)")
    lines.append("")
    if diagnostic.top_blocked_signals:
        lines.append("| 차단 키 | 건수 | 평균 VWAP 괴리 | 평균 10s 매수비중 | 샘플 사유 |")
        lines.append("|---|---:|---:|---:|---|")
        for bs in diagnostic.top_blocked_signals:
            vwap_s = f"{bs.avg_vwap_gap_pct:+.2f}%" if bs.avg_vwap_gap_pct is not None else "-"
            buy_s = f"{bs.avg_buy_ratio_10s:.2f}" if bs.avg_buy_ratio_10s is not None else "-"
            lines.append(f"| `{bs.block_key}` | {bs.count} | {vwap_s} | {buy_s} | {bs.sample_reason[:80]} |")
    else:
        lines.append("_차단 시그널 기록 없음_")
    lines.append("")

    lines.extend(
        [
            "## 3. LLM 개선 후보안 및 하드 바운드 검증",
            "",
            f"> {proposal_summary or '(요약 없음)'}",
            "",
        ]
    )
    if validated_candidates:
        for vc in validated_candidates:
            status = "ACCEPTED (검증 통과)" if vc.accepted else f"REJECTED ({', '.join(vc.rejection_reasons)})"
            lines.append(f"### 후보: `{vc.candidate.name}` — **{status}**")
            lines.append(f"- **가설**: {vc.candidate.hypothesis}")
            lines.append(f"- **기대 효과**: {vc.candidate.expected_effect}")
            patch_items = ", ".join(f"`{k}={v}`" for k, v in vc.candidate.parameter_patch.items())
            lines.append(f"- **패치**: {patch_items or '(없음)'}")
            lines.append("")
    else:
        lines.append("_제안된 후보안 없음_")
        lines.append("")

    lines.extend(
        [
            "## 4. Baseline vs Candidate Train/Val A/B 성과 비교",
            "",
            *_format_ab_table(evaluation),
            "",
        ]
    )

    if winner_diff.strip():
        lines.extend(
            [
                "## 5. 채택 후보 `config/strategy.yaml` 변경 Diff",
                "",
                "```diff",
                winner_diff.rstrip(),
                "```",
                "",
            ]
        )

    return "\n".join(lines)


def build_eod_report_payload(
    *,
    report_id: str,
    generated_at_kst: datetime,
    diagnostic: DiagnosticReport,
    proposal_summary: str,
    proposer_model: str,
    validated_candidates: list[ValidatedCandidate],
    evaluation: EvaluationReport,
    candidate_diffs: dict[str, str] | None = None,
    winner_diff: str = "",
    pr_result: PRCreationResult | None = None,
) -> dict[str, Any]:
    """Build structured JSON payload co-saved alongside `eod_YYYYMMDD_HHMM.md` for the web dashboard."""
    diffs = candidate_diffs or {}
    eval_by_name = {ev.name: ev for ev in evaluation.candidates}
    verdict = "ACCEPTED" if evaluation.verdict == "CANDIDATE_SELECTED" else "NO_CHANGE"

    candidates_payload: list[dict[str, Any]] = []
    for vc in validated_candidates:
        name = vc.candidate.name
        ev = eval_by_name.get(name)
        yaml_diff = diffs.get(name, "")
        if not yaml_diff and name == evaluation.winner_name:
            yaml_diff = winner_diff
        candidates_payload.append(
            {
                "name": name,
                "hypothesis": vc.candidate.hypothesis,
                "expected_effect": vc.candidate.expected_effect,
                "parameter_patch": dict(
                    vc.normalized_patch if vc.normalized_patch else vc.candidate.parameter_patch
                ),
                "hard_bound_accepted": vc.accepted,
                "hard_bound_rejection_reasons": list(vc.rejection_reasons),
                "yaml_diff": yaml_diff,
                "evaluated": ev is not None,
                "train": ev.train.model_dump(mode="json") if ev is not None else None,
                "val": ev.val.model_dump(mode="json") if ev is not None else None,
                "regression_passed": ev.regression_passed if ev is not None else None,
                "regression_detail": ev.regression_detail if ev is not None else "",
                "passed_gate": ev.passed_gate if ev is not None else False,
                "gate_reasons": list(ev.gate_reasons) if ev is not None else [],
                "val_pnl_delta_krw": ev.val_pnl_delta_krw if ev is not None else None,
                "train_pnl_delta_krw": ev.train_pnl_delta_krw if ev is not None else None,
                "val_mdd_delta_pct": ev.val_mdd_delta_pct if ev is not None else None,
                "is_winner": name == evaluation.winner_name,
            }
        )

    pr_payload = (
        pr_result.model_dump(mode="json")
        if pr_result is not None
        else {
            "created": False,
            "status": "dry_run",
            "branch": None,
            "pr_url": None,
            "method": None,
            "diff": winner_diff,
            "detail": "",
        }
    )

    return {
        "schema_version": 1,
        "report_id": report_id,
        "generated_at": generated_at_kst.astimezone(_KST).isoformat(),
        "verdict": verdict,
        "raw_verdict": evaluation.verdict,
        "verdict_reason": evaluation.verdict_reason,
        "winner_name": evaluation.winner_name,
        "proposer_model": proposer_model,
        "proposal_summary": proposal_summary,
        "pr": pr_payload,
        "kpi": {
            "trading_dates": list(diagnostic.trading_dates),
            "db_path": diagnostic.db_path,
            "total_trades": diagnostic.total_trades,
            "win_count": diagnostic.win_count,
            "loss_count": diagnostic.loss_count,
            "win_rate_pct": diagnostic.win_rate_pct,
            "gross_pnl_krw": diagnostic.gross_pnl_krw,
            "net_pnl_krw": diagnostic.net_pnl_krw,
            "total_cost_krw": diagnostic.total_cost_krw,
            "gross_positive_net_negative_count": diagnostic.gross_positive_net_negative_count,
            "avg_hold_seconds": diagnostic.avg_hold_seconds,
            "profit_factor": diagnostic.profit_factor,
            "max_drawdown_pct": diagnostic.max_drawdown_pct,
            "max_drawdown_krw": diagnostic.max_drawdown_krw,
            "total_decisions": diagnostic.total_decisions,
            "approved_decisions": diagnostic.approved_decisions,
            "fallback_count": diagnostic.fallback_count,
            "avg_llm_latency_ms": diagnostic.avg_llm_latency_ms,
            "blocked_signals_total": diagnostic.blocked_signals_total,
        },
        "breakdowns": {
            "exit_reason": {k: v.model_dump(mode="json") for k, v in diagnostic.by_exit_reason.items()},
            "trigger_type": {k: v.model_dump(mode="json") for k, v in diagnostic.by_trigger_type.items()},
            "detection_source": {
                k: v.model_dump(mode="json") for k, v in diagnostic.by_detection_source.items()
            },
            "market_regime": {
                k: v.model_dump(mode="json") for k, v in diagnostic.by_market_regime.items()
            },
            "is_3m_uptrend": {
                k: v.model_dump(mode="json") for k, v in diagnostic.by_3m_uptrend.items()
            },
            "program_delta_5m_krw": {
                k: v.model_dump(mode="json") for k, v in diagnostic.by_program_delta_5m.items()
            },
        },
        "top_loss_patterns": [lp.model_dump(mode="json") for lp in diagnostic.top_loss_patterns],
        "top_blocked_signals": [bs.model_dump(mode="json") for bs in diagnostic.top_blocked_signals],
        "split": evaluation.split.model_dump(mode="json"),
        "ab_comparison": {
            "baseline_regression_passed": evaluation.baseline_regression_passed,
            "baseline_regression_detail": evaluation.baseline_regression_detail,
            "baseline": {
                "train": evaluation.baseline_train.model_dump(mode="json"),
                "val": evaluation.baseline_val.model_dump(mode="json"),
            },
            "candidates": candidates_payload,
        },
        "winner_diff": winner_diff,
    }


def save_eod_report(
    markdown_text: str,
    *,
    report_dir: Path | str = Path("data/reports"),
    now_kst: datetime | None = None,
    structured_payload: dict[str, Any] | None = None,
) -> Path:
    """Write Markdown report (`eod_YYYYMMDD_HHMM.md`) and optional sibling JSON (`*.json`)."""
    ts = (now_kst or datetime.now(_KST)).astimezone(_KST)
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eod_{ts.strftime('%Y%m%d_%H%M')}.md"
    path.write_text(markdown_text, encoding="utf-8")
    if structured_payload is not None:
        payload = dict(structured_payload)
        payload.setdefault("report_id", path.stem)
        json_path = path.with_suffix(".json")
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return path


def parse_github_owner_repo(remote_url: str) -> tuple[str, str] | None:
    """Extract `(owner, repo)` from an HTTPS or SSH GitHub remote URL."""
    match = _GITHUB_REMOTE_RE.search(remote_url.strip())
    if not match:
        return None
    return match.group(1), match.group(2)


def build_pr_body(
    *,
    winner: CandidateEvaluation,
    diagnostic: DiagnosticReport,
    evaluation: EvaluationReport,
    diff_text: str,
) -> str:
    """Construct GitHub PR description containing hypothesis, diff, and Train/Val A/B table."""
    lines = [
        f"## EOD 자동 파라미터 튜닝 후보: `{winner.name}`",
        "",
        "> [!IMPORTANT]",
        "> **자동 머지 비활성화**: 본 PR은 EOD 오프라인 Train/Val A/B 게이트를 통과한 제안이며, "
        "사용자가 변경 diff와 성과를 검토한 뒤 직접 머지해야 합니다.",
        "",
        "### 가설 및 근거",
        f"- **가설**: {winner.hypothesis}",
        f"- **기대 효과**: {winner.expected_effect}",
        f"- **분석 기간**: {len(diagnostic.trading_dates)}거래일 / 총 {diagnostic.total_trades}건 "
        f"(Net {diagnostic.net_pnl_krw:+,.0f}원, MDD {diagnostic.max_drawdown_pct:.2f}%)",
        f"- **게이트 판정**: `{', '.join(winner.gate_reasons)}`",
        f"- **회귀 시나리오(`sample_all_scenarios.jsonl`)**: `{'PASS' if winner.regression_passed else 'FAIL'}` "
        f"({winner.regression_detail})",
        "",
        "### Train / Validation A/B 성과 비교",
        "",
        *_format_ab_table(evaluation),
        "",
        "### `config/strategy.yaml` 변경 Diff",
        "",
        "```diff",
        diff_text.rstrip(),
        "```",
    ]
    return "\n".join(lines)


def _resolve_tool_bin(tool_name: str) -> str:
    venv_candidate = Path(sys.executable).parent / tool_name
    if venv_candidate.exists():
        return str(venv_candidate)
    return shutil.which(tool_name) or tool_name


def create_tuning_pr(
    *,
    repo_root: Path,
    strategy_rel_path: Path | str = Path("config/strategy.yaml"),
    diagnostic: DiagnosticReport,
    evaluation: EvaluationReport,
    base_branch: str = "main",
    now_kst: datetime | None = None,
    github_token: str | None = None,
    run_cmd: CommandRunner = _default_run_cmd,
    http_post: HttpPostFn = _default_http_post,
) -> PRCreationResult:
    """Safely patch `config/strategy.yaml` in an isolated git worktree, verify ruff+pytest, push, and open PR.

    NEVER pushes to `main` and NEVER auto-merges.
    """
    if evaluation.verdict != "CANDIDATE_SELECTED" or not evaluation.winner_name:
        return PRCreationResult(
            created=False,
            status="skipped_no_change",
            detail=evaluation.verdict_reason,
        )

    winner = next(
        (ev for ev in evaluation.candidates if ev.name == evaluation.winner_name),
        None,
    )
    if winner is None:
        return PRCreationResult(
            created=False,
            status="skipped_missing_winner",
            detail=f"Winner {evaluation.winner_name!r} not found in evaluation candidates",
        )

    ts = (now_kst or datetime.now(_KST)).astimezone(_KST)
    branch_name = f"auto-tune/{ts.strftime('%Y%m%d-%H%M')}"
    if not branch_name.startswith("auto-tune/") or branch_name in ("main", "master"):
        raise ValueError(f"Refusing unsafe target branch name: {branch_name!r}")

    strategy_rel = Path(strategy_rel_path)
    original_strategy_path = repo_root / strategy_rel
    original_yaml = original_strategy_path.read_text(encoding="utf-8")
    patched_yaml = update_strategy_yaml_text(original_yaml, winner.parameter_patch)
    diff_text = build_yaml_diff(original_yaml, patched_yaml, filename=str(strategy_rel))
    if not diff_text.strip():
        return PRCreationResult(
            created=False,
            status="skipped_empty_diff",
            branch=branch_name,
            detail="Patched strategy.yaml produced no changes vs baseline",
        )

    worktree_dir = Path(tempfile.mkdtemp(prefix=f"tape_pilot_autotune_{ts.strftime('%Y%m%d_%H%M')}_"))
    # Remove empty dir before `git worktree add` creates it cleanly
    shutil.rmtree(worktree_dir, ignore_errors=True)
    worktree_created = False

    try:
        wt_add = run_cmd(
            ["git", "worktree", "add", "-b", branch_name, str(worktree_dir), "HEAD"],
            repo_root,
        )
        if wt_add.returncode != 0:
            return PRCreationResult(
                created=False,
                status="git_worktree_failed",
                branch=branch_name,
                diff=diff_text,
                detail=(wt_add.stderr or wt_add.stdout).strip(),
            )
        worktree_created = True

        # Write patched strategy.yaml inside the isolated worktree (production checkout untouched!)
        wt_strategy_path = worktree_dir / strategy_rel
        wt_strategy_path.parent.mkdir(parents=True, exist_ok=True)
        wt_strategy_path.write_text(patched_yaml, encoding="utf-8")

        # Gate 1: ruff check
        ruff_bin = _resolve_tool_bin("ruff")
        ruff_res = run_cmd([ruff_bin, "check", "src", "tests", "scripts"], worktree_dir)
        if ruff_res.returncode != 0:
            return PRCreationResult(
                created=False,
                status="ruff_failed",
                branch=branch_name,
                diff=diff_text,
                detail=(ruff_res.stderr or ruff_res.stdout).strip()[:800],
            )

        # Gate 2: pytest
        pytest_bin = _resolve_tool_bin("pytest")
        pytest_res = run_cmd([pytest_bin, "-q"], worktree_dir)
        if pytest_res.returncode != 0:
            return PRCreationResult(
                created=False,
                status="pytest_failed",
                branch=branch_name,
                diff=diff_text,
                detail=(pytest_res.stderr or pytest_res.stdout).strip()[:800],
            )

        # Commit ONLY strategy.yaml on the auto-tune branch
        add_res = run_cmd(["git", "add", str(strategy_rel)], worktree_dir)
        if add_res.returncode != 0:
            return PRCreationResult(
                created=False,
                status="git_add_failed",
                branch=branch_name,
                diff=diff_text,
                detail=(add_res.stderr or add_res.stdout).strip(),
            )

        commit_msg = (
            f"chore(auto-tune): {winner.name} "
            f"(val {winner.val_pnl_delta_krw:+,.0f} KRW, MDD {winner.val.max_drawdown_pct:.2f}%)"
        )
        commit_res = run_cmd(["git", "commit", "-m", commit_msg], worktree_dir)
        if commit_res.returncode != 0:
            return PRCreationResult(
                created=False,
                status="git_commit_failed",
                branch=branch_name,
                diff=diff_text,
                detail=(commit_res.stderr or commit_res.stdout).strip(),
            )

        # Push ONLY the auto-tune branch (explicit refspec, never main)
        push_res = run_cmd(["git", "push", "-u", "origin", branch_name], worktree_dir)
        if push_res.returncode != 0:
            return PRCreationResult(
                created=False,
                status="git_push_failed",
                branch=branch_name,
                diff=diff_text,
                detail=(push_res.stderr or push_res.stdout).strip(),
            )

        pr_title = f"chore(auto-tune): {winner.name} (Val {winner.val_pnl_delta_krw:+,.0f}원)"
        pr_body = build_pr_body(
            winner=winner,
            diagnostic=diagnostic,
            evaluation=evaluation,
            diff_text=diff_text,
        )

        # Create PR via `gh pr create` first (NEVER pass --auto or merge flags!)
        gh_res = run_cmd(
            [
                "gh",
                "pr",
                "create",
                "--base",
                base_branch,
                "--head",
                branch_name,
                "--title",
                pr_title,
                "--body",
                pr_body,
            ],
            worktree_dir,
        )
        if gh_res.returncode == 0:
            pr_url = gh_res.stdout.strip().splitlines()[-1].strip() if gh_res.stdout.strip() else None
            return PRCreationResult(
                created=True,
                status="pr_created",
                branch=branch_name,
                pr_url=pr_url,
                method="gh",
                diff=diff_text,
                detail="Pull Request created via gh CLI (manual review/merge required)",
            )

        # Fallback: GitHub REST API with GITHUB_TOKEN
        token = (github_token if github_token is not None else os.getenv("GITHUB_TOKEN", "")).strip()
        if not token:
            return PRCreationResult(
                created=False,
                status="pr_create_failed",
                branch=branch_name,
                diff=diff_text,
                detail=f"gh pr create failed ({(gh_res.stderr or gh_res.stdout).strip()}) and GITHUB_TOKEN is unset",
            )

        remote_res = run_cmd(["git", "remote", "get-url", "origin"], worktree_dir)
        parsed = parse_github_owner_repo(remote_res.stdout) if remote_res.returncode == 0 else None
        if parsed is None:
            return PRCreationResult(
                created=False,
                status="pr_create_failed",
                branch=branch_name,
                diff=diff_text,
                detail=f"Could not parse GitHub owner/repo from origin URL: {remote_res.stdout.strip()!r}",
            )

        owner, repo = parsed
        api_url = f"https://api.github.com/repos/{owner}/{repo}/pulls"
        status_code, resp_json = http_post(
            api_url,
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            {
                "title": pr_title,
                "body": pr_body,
                "head": branch_name,
                "base": base_branch,
            },
        )
        if status_code in (200, 201):
            return PRCreationResult(
                created=True,
                status="pr_created",
                branch=branch_name,
                pr_url=str(resp_json.get("html_url") or ""),
                method="github_rest_api",
                diff=diff_text,
                detail="Pull Request created via GitHub REST API (manual review/merge required)",
            )

        return PRCreationResult(
            created=False,
            status="pr_create_failed",
            branch=branch_name,
            diff=diff_text,
            detail=f"GitHub REST API returned HTTP {status_code}: {resp_json.get('message', '')}",
        )
    finally:
        if worktree_created:
            run_cmd(["git", "worktree", "remove", "--force", str(worktree_dir)], repo_root)
        shutil.rmtree(worktree_dir, ignore_errors=True)
