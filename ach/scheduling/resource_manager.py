"""A simple global budget tracker shared across the runtime.

All actions (inference, spawn, messages, retrieval) consume from a single pool,
matching the cost abstraction in Section 17.
"""

from __future__ import annotations


class Budget:
    """Finite resource pool."""

    def __init__(self, total: float):
        if total < 0:
            raise ValueError("total budget must be non-negative")
        self.total = total
        self.remaining = total

    def spend(self, amount: float = 0.0) -> float:
        """Spend up to ``amount`` and return what was actually spent."""
        if amount <= 0:
            return 0.0
        spent = min(amount, self.remaining)
        self.remaining -= spent
        return spent

    def can_afford(self, amount: float) -> bool:
        return amount <= self.remaining

    def exhausted(self) -> bool:
        return self.remaining <= 0
