"""Agent budget enforcement (Requirement 16.1, 16.4).

``AgentBudget`` is an operator-configured cap on cumulative token consumption and
cumulative compute spend within an operator-defined measurement window. The
adapter consults the budget BEFORE executing any agent activity; if the activity
would push either total past its cap, the budget rejects it *before* execution
and the already-accumulated window totals are retained (never rolled back).

The budget carries no notion of time itself — the operator decides what a
"window" means and calls :meth:`reset_window` when a new window starts. This
keeps the budget deterministic and trivially testable offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(Exception):
    """Raised when a requested activity would exceed the configured budget.

    The exception is raised BEFORE the activity executes, so no tokens/compute
    are consumed and the current window totals remain intact (Requirement 16.4).
    """

    def __init__(self, resource: str, requested: float, used: float, limit: float):
        self.resource = resource
        self.requested = requested
        self.used = used
        self.limit = limit
        super().__init__(
            f"agent budget exceeded for {resource!r}: "
            f"requested {requested} + used {used} > limit {limit}"
        )


@dataclass
class AgentBudget:
    """Operator-configured cumulative token + compute-spend cap per window.

    Attributes:
        max_tokens: Maximum cumulative token count allowed in the window.
        max_compute_spend: Maximum cumulative compute spend allowed in the window.
        window: Operator-defined label for the current measurement window.
    """

    max_tokens: int
    max_compute_spend: float
    window: str = "default"
    _tokens_used: int = field(default=0, init=False)
    _compute_used: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.max_tokens < 0 or self.max_compute_spend < 0:
            raise ValueError("budget limits must be non-negative")

    # ------------------------------------------------------------------
    # read-only totals
    # ------------------------------------------------------------------
    @property
    def tokens_used(self) -> int:
        return self._tokens_used

    @property
    def compute_used(self) -> float:
        return self._compute_used

    @property
    def remaining_tokens(self) -> int:
        return self.max_tokens - self._tokens_used

    @property
    def remaining_compute(self) -> float:
        return self.max_compute_spend - self._compute_used

    # ------------------------------------------------------------------
    # pre-execution admission control
    # ------------------------------------------------------------------
    def would_exceed(self, tokens: int = 0, compute: float = 0.0) -> bool:
        """True when consuming ``tokens``/``compute`` would exceed either cap."""
        if tokens < 0 or compute < 0:
            raise ValueError("requested tokens/compute must be non-negative")
        return (
            self._tokens_used + tokens > self.max_tokens
            or self._compute_used + compute > self.max_compute_spend
        )

    def check(self, tokens: int = 0, compute: float = 0.0) -> None:
        """Reject BEFORE execution if the activity would exceed the budget.

        Raises :class:`BudgetExceeded` without mutating the retained window
        totals (Requirement 16.4).
        """
        if tokens < 0 or compute < 0:
            raise ValueError("requested tokens/compute must be non-negative")
        if self._tokens_used + tokens > self.max_tokens:
            raise BudgetExceeded(
                "tokens", tokens, self._tokens_used, self.max_tokens
            )
        if self._compute_used + compute > self.max_compute_spend:
            raise BudgetExceeded(
                "compute", compute, self._compute_used, self.max_compute_spend
            )

    # ------------------------------------------------------------------
    # post-execution accounting
    # ------------------------------------------------------------------
    def consume(self, tokens: int = 0, compute: float = 0.0) -> None:
        """Record actual consumption after a successful activity."""
        if tokens < 0 or compute < 0:
            raise ValueError("consumed tokens/compute must be non-negative")
        self._tokens_used += tokens
        self._compute_used += compute

    def is_exhausted(self) -> bool:
        """True when either cap has been fully reached."""
        return (
            self._tokens_used >= self.max_tokens
            or self._compute_used >= self.max_compute_spend
        )

    def reset_window(self, window: str | None = None) -> None:
        """Start a fresh measurement window, clearing the retained totals."""
        self._tokens_used = 0
        self._compute_used = 0.0
        if window is not None:
            self.window = window

    def snapshot(self) -> dict:
        """Operator-visible view of the current window's totals and caps."""
        return {
            "window": self.window,
            "tokens_used": self._tokens_used,
            "max_tokens": self.max_tokens,
            "compute_used": self._compute_used,
            "max_compute_spend": self.max_compute_spend,
        }
