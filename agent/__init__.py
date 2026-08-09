"""Phase 2 — Prime Agent integration (agentic self-improvement layer).

This package is the INTEGRATION BOUNDARY only. The external Prime Agent harness,
the frontier LLM, and the sandbox/compute runtime are all abstracted behind
injected interfaces (see :mod:`agent.prime_adapter`). Nothing in this package
makes real network / LLM / sandbox calls, and ``prime-agent`` is NOT a runtime
dependency — real implementations are supplied by the operator when wiring
production credentials (see ``agent/README.md``).

Phase 2 is GATED: it may only start once the Phase-1 grounded model has been
*measured* to beat random on a labelled held-out subset (see :mod:`agent.gate`),
and is blocked entirely under a Branch C grounding decision.
"""

from agent.budget import AgentBudget, BudgetExceeded
from agent.gate import (
    GateResult,
    PhaseGateError,
    require_phase2_authorized,
    verify_phase2_gate,
)
from agent.prime_adapter import (
    AgentMode,
    AgentResult,
    AgentTimeout,
    FailClosedEvent,
    FakeLLMClient,
    FakeSandbox,
    FakePrimeAgentHarness,
    LLMClient,
    LLMResponse,
    OutOfSandboxExecution,
    PrimeAgentAdapter,
    PrimeAgentHarness,
    SandboxResult,
    SandboxRuntime,
    ScopedCredentialError,
    SkillFailure,
    validate_sandbox_credentials,
)

__all__ = [
    "AgentBudget",
    "BudgetExceeded",
    "GateResult",
    "PhaseGateError",
    "require_phase2_authorized",
    "verify_phase2_gate",
    "AgentMode",
    "AgentResult",
    "AgentTimeout",
    "FailClosedEvent",
    "FakeLLMClient",
    "FakeSandbox",
    "FakePrimeAgentHarness",
    "LLMClient",
    "LLMResponse",
    "OutOfSandboxExecution",
    "PrimeAgentAdapter",
    "PrimeAgentHarness",
    "SandboxResult",
    "SandboxRuntime",
    "ScopedCredentialError",
    "SkillFailure",
    "validate_sandbox_credentials",
]
