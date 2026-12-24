"""Reasoning-LLM strategy parameter proposer with strict whitelist & cost-defense hard bounds.

Uses reasoning Gemini (`gemini-4-neon` by default, configurable via `EOD_OPTIMIZER_MODEL`)
or a deterministic `MockOptimizerProposer` to propose 1~3 parameter candidates for
`config/strategy.yaml`. Every candidate is strictly validated against:
1. `TUNABLE_PARAM_BOUNDS` whitelist & numeric min/max bounds
2. Cost-defense invariants (`trailing_stop_activation_pct - trailing_stop_pct >= 0.35`,
   `min_hold_sec_for_llm_exit >= 30.0`, etc.)
3. Full `StrategyConfig` Pydantic validation
"""

from __future__ import annotations

import asyncio
import copy
import difflib
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import yaml
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError

from tape_pilot.config import AppSettings, StrategyConfig, ThinkingLevelSetting
from tape_pilot.optimizer.analyzer import DiagnosticReport

logger = logging.getLogger(__name__)

DEFAULT_EOD_OPTIMIZER_MODEL = "gemini-4-neon"
MIN_TRAILING_NET_SPREAD_PCT = 0.35
MIN_HOLD_SEC_FOR_LLM_EXIT_FLOOR = 30.0
MIN_TRAILING_PROFIT_FLOOR_PCT = 0.25


@dataclass(frozen=True, slots=True)
class ParamBound:
    """Strict numeric bound for a single whitelisted `config/strategy.yaml` dot-path."""

    min_value: float
    max_value: float
    value_type: type[int] | type[float]
    description: str


# Explicit allowlist of tunable strategy.yaml dot-paths.
# Security/safety keys (mode, kiwoom.market_data_source, execution.backend,
# risk.daily_max_loss_pct, screener.allow_fallback_trading, max_positions, etc.)
# are intentionally EXCLUDED and physically rejected if proposed.
TUNABLE_PARAM_BOUNDS: dict[str, ParamBound] = {
    # --- Entry gates & fast-track thresholds ---
    "triggers.min_vwap_gap_pct": ParamBound(0.05, 1.50, float, "당일 VWAP 괴리율 진입 하한 (%)"),
    "triggers.max_vwap_gap_pct": ParamBound(2.50, 8.00, float, "당일 VWAP 괴리율 과열 상한 (%)"),
    "triggers.fast_track_min_vwap_gap_pct": ParamBound(0.05, 1.50, float, "패스트트랙 최소 VWAP 괴리율 (%)"),
    "triggers.fast_track_min_buy_vol_ratio_10s": ParamBound(0.58, 0.85, float, "패스트트랙 10초 매수체결 비중 하한"),
    "triggers.fast_track_min_exec_strength_10s": ParamBound(115.0, 220.0, float, "패스트트랙 10초 체결강도 하한 (%)"),
    "triggers.fake_bid_ask_ratio_threshold": ParamBound(2.2, 5.0, float, "허매수 설거지 호가잔량비 차단 기준"),
    "triggers.fake_buy_ratio_threshold": ParamBound(0.45, 0.65, float, "허매수 설거지 매수비중 상한"),
    "triggers.max_last_1m_upper_wick_ratio": ParamBound(0.45, 0.85, float, "직전 1분봉 윗꼬리 추격 차단 상한"),
    "triggers.min_last_1m_body_pct": ParamBound(-1.50, -0.30, float, "직전 1분봉 음봉 몸통 차단 하한 (%)"),
    "triggers.post_exit_cooldown_sec": ParamBound(60.0, 600.0, float, "청산 후 동일 종목 재진입 쿨다운 (초)"),
    "triggers.presets.aggressive.entry_cooldown_seconds": ParamBound(10, 90, int, "공격 프리셋 종목별 진입 쿨다운 (초)"),
    "triggers.presets.aggressive.min_buy_vol_ratio_10s": ParamBound(0.58, 0.82, float, "공격 프리셋 10초 매수체결 비중 하한"),
    "triggers.presets.aggressive.min_exec_strength_10s": ParamBound(115.0, 200.0, float, "공격 프리셋 10초 체결강도 하한 (%)"),
    "triggers.presets.aggressive.min_exec_strength_delta_pp": ParamBound(3.0, 20.0, float, "공격 프리셋 체결강도 상승폭 (%p)"),
    "triggers.presets.aggressive.min_tps_10s": ParamBound(1.5, 8.0, float, "공격 프리셋 초당 체결건수 하한"),
    "triggers.presets.aggressive.min_tick_acceleration": ParamBound(1.1, 3.0, float, "공격 프리셋 틱 가속도 배율 하한"),
    "triggers.presets.aggressive.max_from_high_1m_pct": ParamBound(-0.8, 0.0, float, "공격 프리셋 1분 고가 대비 허용 괴리 (%)"),
    "presets.aggressive.min_confidence": ParamBound(0.55, 0.85, float, "공격 프리셋 LLM 신뢰도 하한"),
    # --- Exit / hold / trailing stop cost-defense knobs ---
    "triggers.min_hold_sec_for_llm_exit": ParamBound(30.0, 180.0, float, "진입 후 LLM 청산 최소 유예시간 (초, >=30)"),
    "triggers.position_review_interval_seconds": ParamBound(45, 240, int, "보유 종목 정기 LLM 재평가 간격 (초)"),
    "triggers.time_stop_sec": ParamBound(120.0, 600.0, float, "보유 시간 초과 타임스탑 기준 (초)"),
    "triggers.periodic_noise_min_pnl_pct": ParamBound(-0.60, -0.15, float, "정기 점검 스킵 노이즈 하한 (%)"),
    "triggers.periodic_noise_max_pnl_pct": ParamBound(0.35, 1.00, float, "정기 점검 스킵 노이즈 상한 (%)"),
    "triggers.urgent_sell_buy_ratio_threshold": ParamBound(0.20, 0.42, float, "긴급 매도폭탄 10초 매수비중 기준"),
    "triggers.urgent_sell_min_tps_10s": ParamBound(1.5, 6.0, float, "긴급 매도폭탄 최소 초당 체결건수"),
    "triggers.urgent_vwap_break_pct": ParamBound(-0.80, -0.15, float, "긴급 VWAP 이탈 기준 (%)"),
    "triggers.urgent_vwap_break_min_loss_pct": ParamBound(-0.80, -0.15, float, "긴급 VWAP 이탈 최소 평가손실 (%)"),
    "risk.trailing_stop_activation_pct": ParamBound(0.70, 2.50, float, "트레일링 스탑 활성화 수익률 (%)"),
    "risk.trailing_stop_pct": ParamBound(0.30, 1.20, float, "트레일링 스탑 고점 대비 하락폭 (%)"),
    "risk.trailing_min_profit_pct": ParamBound(0.25, 1.00, float, "트레일링 스탑 최소 이익 보전 바닥선 (%)"),
    "risk.llm_sell_weak_profit_guard_pct": ParamBound(0.25, 0.80, float, "약수익권 조기 LLM_SELL 차단 상한 (%)"),
    "risk.max_daily_trades": ParamBound(4, 20, int, "일일 최대 신규 진입 횟수"),
    # --- Market regime & program supply filters ---
    "market_regime.risk_off_5m_drop_pct": ParamBound(-0.60, -0.10, float, "시장 레짐 5분 급락 RISK_OFF 기준 (%)"),
    "market_regime.risk_on_5m_rise_pct": ParamBound(0.10, 0.60, float, "시장 레짐 5분 상승 RISK_ON 기준 (%)"),
    "market_regime.risk_off_day_drop_pct": ParamBound(-3.00, -0.80, float, "시장 레짐 당일 급락 RISK_OFF 기준 (%)"),
    "program_supply.net_sell_surge_5m_krw": ParamBound(
        -5_000_000_000,
        -200_000_000,
        int,
        "최근 5분 프로그램 순매도 진입 차단 기준 (원)",
    ),
}


class ParameterCandidate(BaseModel):
    """Single candidate parameter patch proposed by the EOD optimizer LLM."""

    name: str = Field(min_length=1, max_length=80)
    hypothesis: str = Field(min_length=1, max_length=600)
    parameter_patch: dict[str, Any] = Field(default_factory=dict)
    expected_effect: str = Field(min_length=1, max_length=400)


class ProposalBatch(BaseModel):
    """Structured output returned by the reasoning LLM proposer (1~3 candidates)."""

    summary: str = Field(default="", max_length=600)
    candidates: list[ParameterCandidate] = Field(default_factory=list, max_length=3)


class ValidatedCandidate(BaseModel):
    """Result of validating a single ParameterCandidate against whitelist & cost-defense invariants."""

    candidate: ParameterCandidate
    accepted: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    normalized_patch: dict[str, int | float] = Field(default_factory=dict)
    patched_strategy: StrategyConfig | None = None


def _get_nested(data: dict[str, Any], dot_path: str) -> Any:
    cursor: Any = data
    for part in dot_path.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            raise KeyError(f"Path {dot_path!r} not found in strategy config")
        cursor = cursor[part]
    return cursor


def _set_nested(data: dict[str, Any], dot_path: str, value: Any) -> None:
    parts = dot_path.split(".")
    cursor: Any = data
    for part in parts[:-1]:
        if not isinstance(cursor, dict) or part not in cursor or not isinstance(cursor[part], dict):
            raise KeyError(f"Parent path for {dot_path!r} not found in strategy config")
        cursor = cursor[part]
    if parts[-1] not in cursor:
        raise KeyError(f"Leaf key {dot_path!r} not found in strategy config")
    cursor[parts[-1]] = value


def apply_parameter_patch(
    base_strategy: StrategyConfig,
    parameter_patch: dict[str, int | float],
) -> tuple[dict[str, Any], StrategyConfig]:
    """Deep-copy `base_strategy`, apply dot-path values, and return `(merged_dict, StrategyConfig)`."""
    merged = copy.deepcopy(base_strategy.model_dump(mode="json"))
    for dot_path, val in parameter_patch.items():
        _set_nested(merged, dot_path, val)
    validated = StrategyConfig.model_validate(merged)
    return merged, validated


def validate_candidate(
    candidate: ParameterCandidate,
    base_strategy: StrategyConfig,
) -> ValidatedCandidate:
    """Validate candidate patch against `TUNABLE_PARAM_BOUNDS`, cost-defense invariants, and StrategyConfig."""
    reasons: list[str] = []
    normalized_patch: dict[str, int | float] = {}

    if not candidate.parameter_patch:
        reasons.append("empty_parameter_patch")
        return ValidatedCandidate(
            candidate=candidate,
            accepted=False,
            rejection_reasons=reasons,
        )

    for raw_key, raw_val in candidate.parameter_patch.items():
        key = str(raw_key).strip()
        if key not in TUNABLE_PARAM_BOUNDS:
            reasons.append(f"non_whitelisted_param:{key}")
            continue

        # Python bool is a subclass of int; explicitly reject booleans
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            reasons.append(f"invalid_type:{key}={raw_val!r}")
            continue

        bound = TUNABLE_PARAM_BOUNDS[key]
        numeric_val = float(raw_val)
        if numeric_val < bound.min_value - 1e-12 or numeric_val > bound.max_value + 1e-12:
            reasons.append(
                f"out_of_bounds:{key}={raw_val} (allowed [{bound.min_value}, {bound.max_value}])"
            )
            continue

        if bound.value_type is int:
            if not float(numeric_val).is_integer():
                reasons.append(f"non_integer_for_int_param:{key}={raw_val}")
                continue
            normalized_patch[key] = int(round(numeric_val))
        else:
            normalized_patch[key] = round(numeric_val, 4)

    if reasons:
        return ValidatedCandidate(
            candidate=candidate,
            accepted=False,
            rejection_reasons=reasons,
        )

    try:
        _, patched = apply_parameter_patch(base_strategy, normalized_patch)
    except (KeyError, ValidationError, ValueError) as exc:
        reasons.append(f"strategy_validation_error:{exc}")
        return ValidatedCandidate(
            candidate=candidate,
            accepted=False,
            rejection_reasons=reasons,
        )

    # --- Mathematical Cost-Defense Invariants ---
    trailing_spread = patched.risk.trailing_stop_activation_pct - patched.risk.trailing_stop_pct
    if trailing_spread + 1e-9 < MIN_TRAILING_NET_SPREAD_PCT:
        reasons.append(
            f"cost_invariant_violation:trailing_activation({patched.risk.trailing_stop_activation_pct}) - "
            f"trailing_stop({patched.risk.trailing_stop_pct}) = {trailing_spread:.3f} < {MIN_TRAILING_NET_SPREAD_PCT}"
        )

    if patched.triggers.min_hold_sec_for_llm_exit + 1e-9 < MIN_HOLD_SEC_FOR_LLM_EXIT_FLOOR:
        reasons.append(
            f"cost_invariant_violation:min_hold_sec_for_llm_exit({patched.triggers.min_hold_sec_for_llm_exit}) "
            f"< {MIN_HOLD_SEC_FOR_LLM_EXIT_FLOOR}"
        )

    if patched.risk.trailing_min_profit_pct + 1e-9 < MIN_TRAILING_PROFIT_FLOOR_PCT:
        reasons.append(
            f"cost_invariant_violation:trailing_min_profit_pct({patched.risk.trailing_min_profit_pct}) "
            f"< {MIN_TRAILING_PROFIT_FLOOR_PCT}"
        )
    if patched.risk.trailing_min_profit_pct >= patched.risk.trailing_stop_activation_pct:
        reasons.append(
            f"cost_invariant_violation:trailing_min_profit_pct({patched.risk.trailing_min_profit_pct}) "
            f">= trailing_stop_activation_pct({patched.risk.trailing_stop_activation_pct})"
        )

    if patched.triggers.min_vwap_gap_pct >= patched.triggers.max_vwap_gap_pct:
        reasons.append("invariant_violation:min_vwap_gap_pct >= max_vwap_gap_pct")

    if patched.triggers.periodic_noise_min_pnl_pct >= patched.triggers.periodic_noise_max_pnl_pct:
        reasons.append(
            "invariant_violation:periodic_noise_min_pnl_pct >= periodic_noise_max_pnl_pct"
        )

    if reasons:
        return ValidatedCandidate(
            candidate=candidate,
            accepted=False,
            rejection_reasons=reasons,
        )

    normalized_candidate = candidate.model_copy(update={"parameter_patch": normalized_patch})
    return ValidatedCandidate(
        candidate=normalized_candidate,
        accepted=True,
        rejection_reasons=[],
        normalized_patch=normalized_patch,
        patched_strategy=patched,
    )


def validate_candidates(
    candidates: list[ParameterCandidate],
    base_strategy: StrategyConfig,
) -> list[ValidatedCandidate]:
    """Validate a batch of candidates, preserving both accepted and rejected entries with reasons."""
    return [validate_candidate(c, base_strategy) for c in candidates]


_YAML_KEY_LINE_RE = re.compile(r"^(\s*)([A-Za-z0-9_]+)\s*:(.*)$")


def _format_yaml_scalar(value: int | float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return f"{value:g}" if abs(value) >= 1e-4 else f"{value:.6f}".rstrip("0").rstrip(".")


def update_strategy_yaml_text(yaml_text: str, parameter_patch: dict[str, int | float]) -> str:
    """Update only patched dot-path scalar values in `config/strategy.yaml` while preserving comments."""
    lines = yaml_text.splitlines(keepends=True)
    updated_keys: set[str] = set()
    stack: list[tuple[int, str]] = []

    new_lines: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            new_lines.append(line)
            continue

        match = _YAML_KEY_LINE_RE.match(line)
        if not match:
            new_lines.append(line)
            continue

        indent_str, key, rest = match.groups()
        indent = len(indent_str)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, key))
        full_path = ".".join(k for _, k in stack)

        if full_path in parameter_patch:
            # Preserve inline comment & exact line ending
            eol = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            rest_no_eol = rest.rstrip("\r\n")
            comment_idx = rest_no_eol.find("#")
            if comment_idx >= 0:
                val_part = rest_no_eol[:comment_idx]
                comment_part = rest_no_eol[comment_idx:]
                leading_ws = val_part[: len(val_part) - len(val_part.lstrip())] or " "
                trailing_ws_len = len(val_part) - len(val_part.rstrip())
                trailing_ws = " " * max(1, trailing_ws_len)
                formatted_val = _format_yaml_scalar(parameter_patch[full_path])
                new_line = f"{indent_str}{key}:{leading_ws}{formatted_val}{trailing_ws}{comment_part}{eol}"
            else:
                formatted_val = _format_yaml_scalar(parameter_patch[full_path])
                new_line = f"{indent_str}{key}: {formatted_val}{eol}"
            new_lines.append(new_line)
            updated_keys.add(full_path)
        else:
            new_lines.append(line)

    missing = sorted(set(parameter_patch.keys()) - updated_keys)
    if missing:
        raise KeyError(f"Could not locate YAML lines for parameter patch keys: {missing}")

    patched_text = "".join(new_lines)
    # Round-trip integrity verification
    parsed = yaml.safe_load(patched_text) or {}
    StrategyConfig.model_validate(parsed)
    for dot_path, expected in parameter_patch.items():
        actual = _get_nested(parsed, dot_path)
        if float(actual) != float(expected):
            raise ValueError(
                f"YAML patch verification mismatch on {dot_path}: expected {expected}, got {actual}"
            )
    return patched_text


def build_yaml_diff(original_text: str, patched_text: str, *, filename: str = "config/strategy.yaml") -> str:
    """Return a clean unified diff between original and patched `config/strategy.yaml`."""
    return "".join(
        difflib.unified_diff(
            original_text.splitlines(keepends=True),
            patched_text.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


def _build_optimizer_system_prompt() -> str:
    bounds_lines = [
        f"- `{k}`: [{b.min_value}, {b.max_value}] ({b.value_type.__name__}) — {b.description}"
        for k, b in TUNABLE_PARAM_BOUNDS.items()
    ]
    bounds_text = "\n".join(bounds_lines)
    return (
        "당신은 한국 주식(KRX) 장중 초단타(Scalping) 전략의 EOD 사후 분석 및 파라미터 튜닝 전문 퀀트 리서처입니다.\n"
        "주어진 SQLite 정량 진단 리포트와 현재 `config/strategy.yaml`을 바탕으로, "
        "과적합을 피하면서 실전 순수익(net_pnl_krw, 왕복 거래비용 ~0.21% 차감 후)과 "
        "최대낙폭(MDD)을 개선할 1~3개의 구체적 후보안(JSON)을 제안하십시오.\n\n"
        "[절대 준수 제약 조건]\n"
        "1. 아래 화이트리스트에 있는 파라미터(dot-path)와 허용 범위만 사용하십시오. 화이트리스트 외 키(mode, kiwoom.market_data_source, execution.backend, risk.daily_max_loss_pct, screener.allow_fallback_trading 등)는 절대 변경하지 마십시오.\n"
        "2. 비용 방어 불변식:\n"
        "   - `risk.trailing_stop_activation_pct - risk.trailing_stop_pct >= 0.35`\n"
        "   - `triggers.min_hold_sec_for_llm_exit >= 30.0`\n"
        "   - `risk.trailing_min_profit_pct >= 0.25` 및 `< risk.trailing_stop_activation_pct`\n"
        "3. 각 후보안은 한 번에 1~4개 파라미터만 절제하여 변경하고, `hypothesis`에 진단 리포트의 구체적 수치를 근거로 명시하십시오.\n"
        "4. 반드시 지정된 JSON 스키마(`summary`, `candidates`)만 출력하십시오.\n\n"
        "[허용 파라미터 화이트리스트 및 범위]\n"
        f"{bounds_text}"
    )


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


class BaseOptimizerProposer(ABC):
    """Abstract interface for EOD parameter proposal providers (Gemini Neon / Mock)."""

    def __init__(self, *, provider_name: str, model: str) -> None:
        self._provider_name = provider_name
        self._model = model

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model(self) -> str:
        return self._model

    @abstractmethod
    async def propose(
        self,
        report: DiagnosticReport,
        current_strategy: StrategyConfig,
    ) -> ProposalBatch:
        """Return 1~3 candidate parameter patches grounded in the EOD DiagnosticReport."""

    async def close(self) -> None:  # noqa: B027
        """Optional cleanup hook."""


class GeminiOptimizerProposer(BaseOptimizerProposer):
    """Reasoning Gemini (`gemini-4-neon`) proposer using latest google-genai `thinking_level`."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_EOD_OPTIMIZER_MODEL,
        thinking_level: ThinkingLevelSetting | str = ThinkingLevelSetting.HIGH,
        timeout_seconds: float = 60.0,
        genai_client: Any | None = None,
    ) -> None:
        resolved_model = (model or DEFAULT_EOD_OPTIMIZER_MODEL).strip()
        super().__init__(provider_name="gemini", model=resolved_model)
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._client = genai_client
        level_key = (
            thinking_level.value.upper()
            if isinstance(thinking_level, ThinkingLevelSetting)
            else str(thinking_level).strip().upper()
        )
        self._thinking_level = genai_types.ThinkingLevel[level_key]

    def _get_client(self) -> Any:
        if self._client is None:
            if not self._api_key.strip():
                raise ValueError("GEMINI_API_KEY is required for GeminiOptimizerProposer")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def close(self) -> None:
        client = self._client
        if client is not None and hasattr(client, "close"):
            client.close()

    def build_user_payload(
        self,
        report: DiagnosticReport,
        current_strategy: StrategyConfig,
    ) -> str:
        """Build JSON input pairing the EOD diagnostic report with current tunable parameter values."""
        raw_cfg = current_strategy.model_dump(mode="json")
        current_tunables = {
            dot_path: _get_nested(raw_cfg, dot_path) for dot_path in TUNABLE_PARAM_BOUNDS
        }
        payload = {
            "diagnostic_report": report.to_prompt_dict(),
            "current_tunable_params": current_tunables,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    async def propose(
        self,
        report: DiagnosticReport,
        current_strategy: StrategyConfig,
    ) -> ProposalBatch:
        client = self._get_client()
        schema = ProposalBatch.model_json_schema()
        config = genai_types.GenerateContentConfig(
            system_instruction=_build_optimizer_system_prompt(),
            response_mime_type="application/json",
            response_json_schema=schema,
            thinking_config=genai_types.ThinkingConfig(
                thinking_level=self._thinking_level,
            ),
        )
        user_payload = self.build_user_payload(report, current_strategy)
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=self._model,
                contents=user_payload,
                config=config,
            ),
            timeout=self._timeout_seconds,
        )
        raw_text = _strip_json_fences(str(getattr(response, "text", "") or ""))
        return ProposalBatch.model_validate_json(raw_text)


class MockOptimizerProposer(BaseOptimizerProposer):
    """Deterministic offline proposer for unit tests, CI, and --provider mock dry-runs."""

    def __init__(
        self,
        *,
        custom_candidates: list[ParameterCandidate] | None = None,
    ) -> None:
        super().__init__(provider_name="mock", model="mock-eod-optimizer")
        self._custom_candidates = custom_candidates

    async def propose(
        self,
        report: DiagnosticReport,
        current_strategy: StrategyConfig,
    ) -> ProposalBatch:
        if self._custom_candidates is not None:
            return ProposalBatch(
                summary="Mock custom candidate batch",
                candidates=list(self._custom_candidates[:3]),
            )

        candidates: list[ParameterCandidate] = []
        t = current_strategy.triggers
        r = current_strategy.risk
        aggr = t.presets[current_strategy.preset]

        # Candidate 1: Tighten entry momentum selectivity (reduce false breakouts / HARD_SL)
        new_buy_ratio = round(min(0.82, aggr.min_buy_vol_ratio_10s + 0.04), 3)
        new_fast_buy = round(min(0.85, t.fast_track_min_buy_vol_ratio_10s + 0.03), 3)
        new_vwap_min = round(min(1.00, t.min_vwap_gap_pct + 0.10), 3)
        candidates.append(
            ParameterCandidate(
                name="tighten_entry_momentum_filter",
                hypothesis=(
                    f"총 {report.total_trades}건(승률 {report.win_rate_pct:.1f}%, 순손익 {report.net_pnl_krw:+,.0f}원) "
                    f"기준 약한 1틱 반등 및 거짓 돌파 진입을 줄이기 위해 10초 매수체결 비중과 최소 VWAP 괴리율을 소폭 상향."
                ),
                parameter_patch={
                    "triggers.presets.aggressive.min_buy_vol_ratio_10s": new_buy_ratio,
                    "triggers.fast_track_min_buy_vol_ratio_10s": new_fast_buy,
                    "triggers.min_vwap_gap_pct": new_vwap_min,
                },
                expected_effect="거짓 돌파 손절 빈도 축소 및 진입 승률·순손익 개선",
            )
        )

        # Candidate 2: Hold & trailing cost-defense refinement
        new_min_hold = round(min(120.0, max(30.0, t.min_hold_sec_for_llm_exit + 15.0)), 1)
        new_review_sec = min(180, t.position_review_interval_seconds + 30)
        new_act = round(min(2.0, max(0.9, r.trailing_stop_activation_pct + 0.10)), 2)
        new_stop = round(max(0.35, min(new_act - 0.45, r.trailing_stop_pct)), 2)
        candidates.append(
            ParameterCandidate(
                name="extend_hold_and_trailing_margin",
                hypothesis=(
                    f"거래비용 차감 전 수익/차감 후 손실 전환 {report.gross_positive_net_negative_count}건, "
                    f"평균 보유 {report.avg_hold_seconds:.1f}초를 개선하기 위해 LLM 청산 유예 및 트레일링 활성화 마진 확대."
                ),
                parameter_patch={
                    "triggers.min_hold_sec_for_llm_exit": new_min_hold,
                    "triggers.position_review_interval_seconds": new_review_sec,
                    "risk.trailing_stop_activation_pct": new_act,
                    "risk.trailing_stop_pct": new_stop,
                },
                expected_effect="왕복비용(~0.21%) 미만 조기 청산 억제 및 추세 수익 연장",
            )
        )

        # Candidate 3: Regime & supply defensive filter
        new_regime_drop = round(max(-0.50, min(-0.15, current_strategy.market_regime.risk_off_5m_drop_pct + 0.05)), 2)
        new_supply_thr = max(-3_000_000_000, current_strategy.program_supply.net_sell_surge_5m_krw + 200_000_000)
        candidates.append(
            ParameterCandidate(
                name="tighten_regime_and_supply_guard",
                hypothesis=(
                    "약세 지수(5분 하락) 및 프로그램 순매도 전환 구간에서의 역추세 진입을 선제 차단해 MDD 완화."
                ),
                parameter_patch={
                    "market_regime.risk_off_5m_drop_pct": new_regime_drop,
                    "program_supply.net_sell_surge_5m_krw": new_supply_thr,
                },
                expected_effect="장세 급락 및 수급 이탈 구간 손실 회피로 Validation MDD 개선",
            )
        )

        return ProposalBatch(
            summary=f"Mock EOD optimizer generated {len(candidates)} deterministic candidates from {report.total_trades} trades.",
            candidates=candidates,
        )


def resolve_optimizer_model(
    settings: AppSettings | None = None,
    explicit_model: str | None = None,
) -> str:
    """Resolve optimizer model with precedence: explicit CLI > EOD_OPTIMIZER_MODEL env > settings > default."""
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    env_val = os.getenv("EOD_OPTIMIZER_MODEL", "").strip()
    if env_val:
        return env_val
    if settings is not None and settings.eod_optimizer_model.strip():
        return settings.eod_optimizer_model.strip()
    return DEFAULT_EOD_OPTIMIZER_MODEL


def create_optimizer_proposer(
    *,
    provider: str = "gemini",
    settings: AppSettings | None = None,
    strategy: StrategyConfig | None = None,
    model: str | None = None,
    genai_client: Any | None = None,
) -> BaseOptimizerProposer:
    """Factory creating either `GeminiOptimizerProposer` (`gemini-4-neon`) or `MockOptimizerProposer`."""
    norm_provider = provider.strip().lower()
    if norm_provider == "mock":
        return MockOptimizerProposer()
    if norm_provider != "gemini":
        raise ValueError(f"Unsupported EOD optimizer provider {provider!r}; use 'gemini' or 'mock'")

    resolved_model = resolve_optimizer_model(settings=settings, explicit_model=model)
    api_key = (
        settings.gemini_api_key.get_secret_value().strip()
        if settings is not None
        else os.getenv("GEMINI_API_KEY", "").strip()
    )
    thinking_level = (
        strategy.llm.review_thinking_level
        if strategy is not None
        else ThinkingLevelSetting.MEDIUM
    )
    return GeminiOptimizerProposer(
        api_key=api_key,
        model=resolved_model,
        thinking_level=thinking_level,
        genai_client=genai_client,
    )
