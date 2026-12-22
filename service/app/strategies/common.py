"""Shared types and pricing helpers for parsing strategies."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import (
    DEEPSEEK_CACHE_HIT_PER_M_USD,
    DEEPSEEK_CACHE_MISS_PER_M_USD,
    DEEPSEEK_OUTPUT_PER_M_USD,
    QWEN_INPUT_PER_M_CNY,
    QWEN_OUTPUT_PER_M_CNY,
    USD_TO_CNY,
)


@dataclass
class StrategyResult:
    questions: list[dict[str, Any]] = field(default_factory=list)
    usage: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    total_pages: int = 0


class StrategyError(RuntimeError):
    """Strategy failure carrying any already-incurred usage records."""

    def __init__(self, message: str, usage: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.usage = usage or []


def _num(val: Any) -> int:
    try:
        return int(val)
    except Exception:
        return 0


def token_counts(usage: dict[str, Any] | None) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from OpenAI-compatible usage."""
    usage = usage or {}
    prompt = _num(usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else usage.get("input_tokens"))
    completion = _num(usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens"))
    total = _num(usage.get("total_tokens")) if usage.get("total_tokens") is not None else prompt + completion
    return prompt, completion, total


def qwen_cost_cny(prompt_tokens: int, completion_tokens: int) -> float:
    return round(prompt_tokens / 1_000_000 * QWEN_INPUT_PER_M_CNY
                 + completion_tokens / 1_000_000 * QWEN_OUTPUT_PER_M_CNY, 6)


def deepseek_cost_usd(usage: dict[str, Any] | None) -> float:
    usage = usage or {}
    prompt = _num(usage.get("prompt_tokens"))
    completion = _num(usage.get("completion_tokens"))
    hit = _num(usage.get("prompt_cache_hit_tokens"))
    if not hit:
        hit = _num((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    miss = _num(usage.get("prompt_cache_miss_tokens"))
    if not miss:
        miss = max(0, prompt - hit)
    usd = (hit / 1_000_000 * DEEPSEEK_CACHE_HIT_PER_M_USD
           + miss / 1_000_000 * DEEPSEEK_CACHE_MISS_PER_M_USD
           + completion / 1_000_000 * DEEPSEEK_OUTPUT_PER_M_USD)
    return round(usd, 8)


def usd_to_cny(usd: float) -> float:
    return round(usd * USD_TO_CNY, 6)


def make_usage(provider: str, model: str, operation: str, calls: int, duration_ms: int | None = None,
               prompt_tokens: int = 0, completion_tokens: int = 0, total_tokens: int | None = None,
               cost_cny: float = 0.0, cost_usd: float = 0.0, detail: dict[str, Any] | None = None,
               billable_units: dict[str, Any] | None = None) -> dict[str, Any]:
    total_tokens = total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
    record: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "operation": operation,
        "calls": int(calls),
        "duration_ms": duration_ms,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total_tokens),
        "cost_cny": round(float(cost_cny), 6),
        "cost_usd": round(float(cost_usd), 8),
    }
    if detail:
        record["detail"] = detail
    if billable_units:
        record["billable_units"] = billable_units
    return record