"""Event-driven LLM decision agent combining TriggerEngine, prompt builder, provider, and Semaphore."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, time
from typing import Any

from tape_pilot.config import StrategyConfig
from tape_pilot.llm_agent.client import BaseLLMProvider, LLMResult
from tape_pilot.llm_agent.prompts import (
    build_llm_user_prompt,
    build_system_prompt,
    serialize_decision_context,
    serialize_multifactor_context,
)
from tape_pilot.llm_agent.triggers import TriggerEngine, TriggerEvaluation
from tape_pilot.models.market import FeatureSnapshot
from tape_pilot.models.order import Position


@dataclass(slots=True)
class AgentEvaluation:
    """Combined Stage-1 trigger + Stage-2 LLM evaluation record."""

    trigger: TriggerEvaluation
    llm_result: LLMResult | None = None
    context_payload: dict[str, Any] | None = None
    multifactor_context: dict[str, Any] | None = None


class LLMDecisionAgent:
    """Orchestrates 2-stage local gating and Semaphore-bounded async LLM calls."""

    def __init__(
        self,
        *,
        strategy: StrategyConfig,
        provider: BaseLLMProvider,
        trigger_engine: TriggerEngine | None = None,
        max_concurrent_calls: int | None = None,
    ) -> None:
        self._strategy = strategy
        self._provider = provider
        self._trigger_engine = trigger_engine or TriggerEngine(strategy)
        concurrency = max_concurrent_calls or strategy.llm.max_concurrent_calls
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._system_prompt = build_system_prompt(strategy.preset, strategy.active_preset)

    @property
    def trigger_engine(self) -> TriggerEngine:
        return self._trigger_engine

    @property
    def provider(self) -> BaseLLMProvider:
        return self._provider

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    async def evaluate(
        self,
        snapshot: FeatureSnapshot,
        *,
        position: Position | None = None,
        has_pending_buy: bool = False,
        has_pending_sell: bool = False,
        available_cash_krw: int = 0,
        now: datetime | None = None,
        now_kst: time | None = None,
        daily_trade_count: int | None = None,
    ) -> AgentEvaluation:
        """Run Stage-1 trigger; if fired, acquire Semaphore and invoke Stage-2 LLM."""
        trig_eval = self._trigger_engine.evaluate(
            snapshot,
            position=position,
            has_pending_buy=has_pending_buy,
            has_pending_sell=has_pending_sell,
            now=now,
            now_kst=now_kst,
            daily_trade_count=daily_trade_count,
        )
        if not trig_eval.triggered or trig_eval.event is None:
            return AgentEvaluation(trigger=trig_eval)

        event_snap = trig_eval.event.snapshot
        ctx = serialize_decision_context(
            event_snap,
            trigger_event=trig_eval.event,
            position=position,
            available_cash_krw=available_cash_krw,
            now=now,
        )
        mf_ctx = serialize_multifactor_context(event_snap)
        user_prompt = build_llm_user_prompt(
            event_snap,
            trigger_event=trig_eval.event,
            position=position,
            available_cash_krw=available_cash_krw,
            now=now,
        )

        async with self._semaphore:
            result = await self._provider.decide(self._system_prompt, user_prompt)

        return AgentEvaluation(
            trigger=trig_eval,
            llm_result=result,
            context_payload=ctx,
            multifactor_context=mf_ctx,
        )
