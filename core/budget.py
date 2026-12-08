"""
Per-run token & cost budget tracker (context-local, not global singleton).
"""

from __future__ import annotations
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from config.settings import settings


PRICE_TABLE = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "default": {"input": 1.00, "output": 3.00},
}


@dataclass
class BudgetTracker:
    max_tokens: int = field(default_factory=lambda: settings.max_tokens_per_run)
    max_cost_usd: float = field(default_factory=lambda: settings.max_cost_usd_per_run)
    tokens_used: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    by_model: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        total = input_tokens + output_tokens
        self.tokens_used += total
        self.calls += 1
        prices = PRICE_TABLE.get(model, PRICE_TABLE["default"])
        cost = (input_tokens / 1_000_000) * prices["input"] + (
            output_tokens / 1_000_000
        ) * prices["output"]
        self.cost_usd += cost
        if model not in self.by_model:
            self.by_model[model] = {"tokens": 0.0, "cost": 0.0, "calls": 0.0}
        self.by_model[model]["tokens"] += total
        self.by_model[model]["cost"] += cost
        self.by_model[model]["calls"] += 1

    def is_exceeded(self) -> bool:
        return self.tokens_used >= self.max_tokens or self.cost_usd >= self.max_cost_usd

    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.tokens_used)

    def summary(self) -> Dict[str, Any]:
        return {
            "tokens_used": self.tokens_used,
            "cost_usd": round(self.cost_usd, 5),
            "calls": self.calls,
            "max_tokens": self.max_tokens,
            "max_cost_usd": self.max_cost_usd,
            "exceeded": self.is_exceeded(),
            "by_model": self.by_model,
        }


_budget_var: ContextVar[Optional[BudgetTracker]] = ContextVar("budget", default=None)


def get_budget() -> BudgetTracker:
    b = _budget_var.get()
    if b is None:
        b = BudgetTracker()
        _budget_var.set(b)
    return b


def reset_budget() -> BudgetTracker:
    b = BudgetTracker()
    _budget_var.set(b)
    return b
