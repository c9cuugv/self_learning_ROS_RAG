"""Prime Agent adapter — the sole boundary to the external harness (R15, R16).

``PrimeAgentAdapter`` is the ONLY component that talks to the external Prime Agent
harness, the frontier LLM, and the sandbox runtime. Every external dependency is
an injected interface (a ``Protocol``), so this package builds the integration
boundary WITHOUT importing or installing ``prime-agent`` and WITHOUT making any
real network / LLM / sandbox calls. Offline fakes (:class:`FakeLLMClient`,
:class:`FakeSandbox`, :class:`FakePrimeAgentHarness`) are provided for tests.

Design guarantees enforced here:

* Exactly one integration mode is active at a time (R15.2).
* Answerer/critic mode answers/critiques a spatial question using the Phase-1
  model as an injected callable tool (R15.3).
* Self-improvement mode inspects Kadane's streaks + training-run history and
  proposes improvements (R15.4).
* ALL agent-generated actions execute inside the sandbox in every mode (R15.5,
  R16.5); code submitted for out-of-sandbox execution is rejected (R16.6).
* External effects flow ONLY through a defined allow-listed interface (R15.6):
  the sandbox namespace exposes nothing but the allow-listed effect callables.
* Skills are registered as Python code in the persistent kernel (R15.7).
* On any tool/skill failure the current action is aborted, an error indication is
  returned, and system state is preserved (R15.8).
* Budget is enforced before execution (R16.4); on dependency timeout or budget
  exhaustion the adapter fails closed and records an operator-visible event
  (R16.2, R16.3) while Phase-1 keeps operating.
* The sandbox is provisioned with NO production DB write credentials — only a
  scoped, operation-restricted API key (R16.7), validated at construction.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional, Protocol, runtime_checkable

from agent.budget import AgentBudget, BudgetExceeded
from agent.gate import GateResult, PhaseGateError


# ---------------------------------------------------------------------------
# exceptions
# ---------------------------------------------------------------------------
class ScopedCredentialError(RuntimeError):
    """Raised when the sandbox config grants credentials beyond the scoped key (R16.7)."""


class OutOfSandboxExecution(RuntimeError):
    """Raised when agent-generated Python is submitted to run outside the sandbox (R16.6)."""


class SkillFailure(RuntimeError):
    """Raised internally when a tool call / skill execution fails (R15.8)."""


class AgentTimeout(TimeoutError):
    """Signals that the LLM or sandbox did not respond within the timeout (R16.2)."""


# ---------------------------------------------------------------------------
# injected interfaces (Protocols) — real impls are out of scope
# ---------------------------------------------------------------------------
@dataclass
class LLMResponse:
    """A frontier-LLM completion plus its token accounting."""

    text: str
    tokens: int = 0


@runtime_checkable
class LLMClient(Protocol):
    """Frontier-LLM reasoning engine. Real impl injects API keys (out of scope)."""

    def complete(self, prompt: str, *, max_tokens: int = 512) -> LLMResponse: ...


@dataclass
class SandboxResult:
    """Result of executing Python inside the sandbox runtime."""

    ok: bool
    value: Any = None
    error: Optional[str] = None


@runtime_checkable
class SandboxRuntime(Protocol):
    """Sandbox/compute runtime that executes the kernel's Python (out of scope)."""

    def run_python(self, code: str) -> SandboxResult: ...


@runtime_checkable
class PrimeAgentHarness(Protocol):
    """External Prime Agent harness. Skills are Python code in the persistent kernel."""

    def register_skill(self, name: str, code: str) -> None: ...

    def registered_skills(self) -> list[str]: ...


# ---------------------------------------------------------------------------
# operator-visible fail-closed event (R16.3)
# ---------------------------------------------------------------------------
@dataclass
class FailClosedEvent:
    """An operator-visible record that the adapter failed closed."""

    trigger: str  # "timeout" | "budget_exhausted"
    detail: str
    mode: str
    timestamp: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# modes + structured result
# ---------------------------------------------------------------------------
class AgentMode(str, Enum):
    IDLE = "idle"
    ANSWERER_CRITIC = "answerer_critic"
    SELF_IMPROVEMENT = "self_improvement"


@dataclass
class AgentResult:
    """Structured outcome of an agent action."""

    ok: bool
    mode: str
    value: Any = None
    error: Optional[str] = None
    fail_closed: bool = False


# ---------------------------------------------------------------------------
# scoped-credential validation (R16.7)
# ---------------------------------------------------------------------------
# Config keys that would grant the sandbox production DB write power. Presence of
# any of these (truthy) is rejected: the sandbox must never hold write creds.
_FORBIDDEN_CRED_KEYS = frozenset(
    {
        "supabase_service_role_key",
        "service_role_key",
        "db_write_url",
        "database_url",
        "db_password",
        "postgres_password",
        "production_db_password",
        "prod_db_url",
        "write_credentials",
        "admin_key",
    }
)


def validate_sandbox_credentials(config: dict) -> None:
    """Validate that a sandbox credential config is safely scoped (R16.7).

    The sandbox may hold ONLY a scoped, operation-restricted API key. A config
    that grants any production database write credential is rejected.

    Args:
        config: Mapping of sandbox credential settings. Must include a truthy
            ``scoped_api_key`` and a non-empty ``allowed_operations`` list, and
            must NOT include any production DB write credential.

    Raises:
        ScopedCredentialError: If a forbidden credential is present, or the
            scoped key / allow-listed operations are missing.
    """
    if not isinstance(config, dict):
        raise ScopedCredentialError("sandbox credential config must be a mapping")

    present_forbidden = [
        k for k in config
        if k.strip().lower() in _FORBIDDEN_CRED_KEYS and config[k]
    ]
    if present_forbidden:
        raise ScopedCredentialError(
            "sandbox must not be provisioned with production DB write credentials; "
            f"forbidden keys present: {sorted(present_forbidden)}"
        )

    if not config.get("scoped_api_key"):
        raise ScopedCredentialError(
            "sandbox config must provide a non-empty 'scoped_api_key'"
        )

    ops = config.get("allowed_operations")
    if not ops or not isinstance(ops, (list, tuple)) or len(ops) == 0:
        raise ScopedCredentialError(
            "sandbox config must restrict the key to a non-empty "
            "'allowed_operations' list"
        )


# ---------------------------------------------------------------------------
# offline fakes (tests only) — NEVER used in production
# ---------------------------------------------------------------------------
class FakeLLMClient:
    """Deterministic offline stand-in for the frontier LLM (no network)."""

    def __init__(self, reply: str = "ok", tokens: int = 1, raise_timeout: bool = False):
        self.reply = reply
        self.tokens = tokens
        self.raise_timeout = raise_timeout
        self.calls: list[str] = []

    def complete(self, prompt: str, *, max_tokens: int = 512) -> LLMResponse:
        self.calls.append(prompt)
        if self.raise_timeout:
            raise AgentTimeout("fake LLM timed out")
        return LLMResponse(text=self.reply, tokens=self.tokens)


class FakeSandbox:
    """Offline sandbox that executes code in a RESTRICTED namespace.

    The only names available to executed code are the allow-listed effect
    callables (R15.6) plus a neutered ``__builtins__``. Any reference to an
    out-of-allow-list name (e.g. ``import os`` or a raw DB client) fails, which
    demonstrates that direct external mutation is impossible from inside the
    sandbox. This mirrors how a real sandbox restricts the kernel globals.
    """

    def __init__(
        self,
        allowlist: Optional[dict[str, Callable[..., Any]]] = None,
        raise_timeout: bool = False,
    ):
        self._allowlist = dict(allowlist or {})
        self.raise_timeout = raise_timeout
        self.executed_code: list[str] = []

    def set_allowlist(self, allowlist: dict[str, Callable[..., Any]]) -> None:
        self._allowlist = dict(allowlist)

    def run_python(self, code: str) -> SandboxResult:
        self.executed_code.append(code)
        if self.raise_timeout:
            raise AgentTimeout("fake sandbox timed out")
        # Restricted globals: only the allow-listed effects, no builtins.
        ns: dict[str, Any] = {"__builtins__": {}, "result": None}
        ns.update(self._allowlist)
        try:
            exec(code, ns)  # noqa: S102 - restricted namespace is the sandbox
        except Exception as exc:  # noqa: BLE001 - report as a failed sandbox run
            return SandboxResult(ok=False, error=f"{type(exc).__name__}: {exc}")
        return SandboxResult(ok=True, value=ns.get("result"))


class FakePrimeAgentHarness:
    """Offline stand-in for the external Prime Agent harness."""

    def __init__(self) -> None:
        self._skills: dict[str, str] = {}

    def register_skill(self, name: str, code: str) -> None:
        self._skills[name] = code

    def registered_skills(self) -> list[str]:
        return sorted(self._skills)

    def skill_code(self, name: str) -> str:
        return self._skills[name]


# ---------------------------------------------------------------------------
# the adapter
# ---------------------------------------------------------------------------
# Skill names registered as Python code in the persistent kernel (R15.7).
SKILL_ANSWER = "answer_spatial_question"
SKILL_CRITIQUE = "critique_prediction"
SKILL_IMPROVE = "drive_self_improvement"

# Effect names exposed through the allow-listed sandbox interface (R15.6).
EFFECT_PREDICT = "predict_spatial"
EFFECT_INSPECT = "inspect_metrics"

# Nominal per-call token / compute costs charged against the budget when the
# injected dependencies do not report their own usage.
_DEFAULT_ACTION_TOKENS = 1
_DEFAULT_ACTION_COMPUTE = 1.0


class PrimeAgentAdapter:
    """Thin boundary wrapping the external Prime Agent harness.

    Keeps Prime Agent an optional, swappable external dependency: the Phase-1
    system remains fully functional without it.
    """

    def __init__(
        self,
        *,
        harness: PrimeAgentHarness,
        llm: LLMClient,
        sandbox: SandboxRuntime,
        budget: AgentBudget,
        sandbox_config: dict,
        gate: GateResult,
        model_tool: Optional[Callable[..., Any]] = None,
        metrics_provider: Optional[Any] = None,
        timeout_seconds: float = 30.0,
    ):
        """Wire the adapter and register skills.

        Args:
            harness: External Prime Agent harness (injected).
            llm: Frontier-LLM reasoning client (injected).
            sandbox: Sandbox runtime that executes kernel Python (injected).
            budget: Operator-configured :class:`AgentBudget`.
            sandbox_config: Sandbox credential config; validated for scoping (R16.7).
            gate: The Phase 2 :class:`GateResult`. Construction is refused unless
                it passed (R14.1/14.3) — Phase 2 must not start on an ungrounded
                model or under Branch C.
            model_tool: Phase-1 model callable used by answerer/critic mode
                (e.g. the grounded model or an ``/api/predict`` caller).
            metrics_provider: Object exposing ``prediction_scores()`` and
                ``training_run_history()`` for self-improvement mode.
            timeout_seconds: Operator-configured dependency timeout (default 30s).
        """
        # R14.1/14.3 — refuse to start Phase 2 unless the gate authorizes it.
        if gate is None or not gate.passed:
            reason = gate.reason if gate is not None else "no gate result supplied"
            raise PhaseGateError(f"Phase 2 not authorized: {reason}")

        # R16.7 — the sandbox must hold only a scoped, operation-restricted key.
        validate_sandbox_credentials(sandbox_config)

        self.harness = harness
        self.llm = llm
        self.sandbox = sandbox
        self.budget = budget
        self.sandbox_config = dict(sandbox_config)
        self.gate = gate
        self._model_tool = model_tool
        self._metrics_provider = metrics_provider
        self.timeout_seconds = float(timeout_seconds)

        self._mode: AgentMode = AgentMode.IDLE
        self._halted: bool = False
        self._fail_closed_events: list[FailClosedEvent] = []

        # Bind allow-listed effects into the sandbox (R15.6). These closures are
        # the ONLY channel through which sandboxed code touches external state.
        if hasattr(self.sandbox, "set_allowlist"):
            self.sandbox.set_allowlist(
                {
                    EFFECT_PREDICT: self._effect_predict,
                    EFFECT_INSPECT: self._effect_inspect_metrics,
                }
            )

        self._register_skills()

    # ------------------------------------------------------------------
    # skill registration (Python code in the persistent kernel) — R15.7
    # ------------------------------------------------------------------
    def _register_skills(self) -> None:
        self.harness.register_skill(
            SKILL_ANSWER,
            f"result = {EFFECT_PREDICT}(question=QUESTION, scene=SCENE)",
        )
        self.harness.register_skill(
            SKILL_CRITIQUE,
            f"result = {EFFECT_PREDICT}(question=QUESTION, scene=SCENE)",
        )
        self.harness.register_skill(
            SKILL_IMPROVE,
            f"result = {EFFECT_INSPECT}()",
        )

    # ------------------------------------------------------------------
    # allow-listed effects (the only external-effect channel) — R15.6
    # ------------------------------------------------------------------
    def _effect_predict(self, question: str, scene: Any) -> Any:
        """Allow-listed effect: call the Phase-1 model tool."""
        if self._model_tool is None:
            raise SkillFailure("no model_tool wired for answerer/critic mode")
        return self._model_tool(question=question, scene=scene)

    def _effect_inspect_metrics(self) -> dict:
        """Allow-listed effect: inspect Kadane's streaks + training-run history."""
        provider = self._metrics_provider
        if provider is None:
            raise SkillFailure("no metrics_provider wired for self-improvement mode")

        from self_learning.kadanes import find_worst_streak

        scores = list(provider.prediction_scores())
        history = list(provider.training_run_history())
        streak = find_worst_streak(scores)
        return {
            "worst_streak_sum": streak.worst_sum,
            "worst_streak_severity": streak.severity,
            "needs_retraining": streak.needs_retraining,
            "training_runs_inspected": len(history),
            "training_run_history": history,
        }

    # ------------------------------------------------------------------
    # mode control — exactly one active at a time (R15.2)
    # ------------------------------------------------------------------
    @property
    def active_mode(self) -> AgentMode:
        return self._mode

    @property
    def is_halted(self) -> bool:
        return self._halted

    @property
    def fail_closed_events(self) -> list[FailClosedEvent]:
        return list(self._fail_closed_events)

    def activate_mode(self, mode: AgentMode) -> None:
        """Activate exactly one integration mode, replacing any previous one."""
        if not isinstance(mode, AgentMode):
            mode = AgentMode(mode)
        self._mode = mode

    def deactivate(self) -> None:
        self._mode = AgentMode.IDLE

    def _require_mode(self, mode: AgentMode) -> None:
        if self._mode is not mode:
            raise SkillFailure(
                f"mode {mode.value!r} is not active (active mode is "
                f"{self._mode.value!r}); exactly one mode runs at a time"
            )

    # ------------------------------------------------------------------
    # sandbox-only execution (R15.5, R16.5, R16.6)
    # ------------------------------------------------------------------
    def execute_agent_code(self, code: str, *, in_sandbox: bool = True) -> SandboxResult:
        """Execute agent-generated Python. Rejects out-of-sandbox execution.

        Every agent-generated action funnels through here so that no code path
        can mutate external resources directly (R15.5). Submitting code with
        ``in_sandbox=False`` is rejected outright (R16.6).
        """
        if not in_sandbox:
            raise OutOfSandboxExecution(
                "agent-generated Python may only run inside the Prime Agent sandbox"
            )
        return self.sandbox.run_python(code)

    # ------------------------------------------------------------------
    # fail-closed handling (R16.2, R16.3)
    # ------------------------------------------------------------------
    def _fail_closed(self, trigger: str, detail: str) -> AgentResult:
        """Halt all agent activity and record an operator-visible event.

        Phase-1 keeps operating without the agentic layer: this returns an error
        indication and never re-raises into a Phase-1 call path.
        """
        self._halted = True
        event = FailClosedEvent(trigger=trigger, detail=detail, mode=self._mode.value)
        self._fail_closed_events.append(event)
        return AgentResult(
            ok=False,
            mode=self._mode.value,
            error=f"fail-closed ({trigger}): {detail}",
            fail_closed=True,
        )

    # ------------------------------------------------------------------
    # mode 1 — answerer / critic (R15.3)
    # ------------------------------------------------------------------
    def answer(
        self,
        question: str,
        scene_ref: Any,
        *,
        critique: bool = False,
        est_tokens: int = _DEFAULT_ACTION_TOKENS,
        est_compute: float = _DEFAULT_ACTION_COMPUTE,
    ) -> AgentResult:
        """Answer or critique a spatial question using the Phase-1 model tool.

        The grounded model is invoked ONLY through the allow-listed effect inside
        the sandbox. Returns an :class:`AgentResult`; failures abort the action
        and preserve state (R15.8), timeouts/budget-exhaustion fail closed.
        """
        if self._halted:
            return AgentResult(
                ok=False, mode=self._mode.value,
                error="agent halted (failed closed); Phase-1 continues without it",
                fail_closed=True,
            )
        try:
            self._require_mode(AgentMode.ANSWERER_CRITIC)
        except SkillFailure as exc:
            return AgentResult(ok=False, mode=self._mode.value, error=str(exc))

        # R16.4 — reject BEFORE execution if the activity would exceed budget.
        try:
            self.budget.check(tokens=est_tokens, compute=est_compute)
        except BudgetExceeded as exc:
            return self._fail_closed("budget_exhausted", str(exc))

        # Frontier-LLM reasoning step; a timeout fails closed (R16.2).
        try:
            llm_resp = self.llm.complete(
                self._build_answer_prompt(question, scene_ref, critique)
            )
        except (AgentTimeout, TimeoutError) as exc:
            return self._fail_closed("timeout", f"LLM: {exc}")
        except Exception as exc:  # noqa: BLE001 - abort action, preserve state (R15.8)
            return AgentResult(ok=False, mode=self._mode.value, error=f"LLM error: {exc}")

        # The actual grounded answer comes from the Phase-1 model, executed inside
        # the sandbox through the allow-listed effect (R15.3, R15.5, R15.6).
        code = self._render_answer_code(question, scene_ref)
        try:
            sandbox_result = self.execute_agent_code(code, in_sandbox=True)
        except (AgentTimeout, TimeoutError) as exc:
            return self._fail_closed("timeout", f"sandbox: {exc}")

        if not sandbox_result.ok:
            # R15.8 — tool/skill failure: abort, return error, preserve state.
            return AgentResult(
                ok=False, mode=self._mode.value,
                error=f"skill failed: {sandbox_result.error}",
            )

        # Only NOW, after success, do we record consumption (R16.4 keeps totals).
        self.budget.consume(tokens=max(est_tokens, llm_resp.tokens), compute=est_compute)
        return AgentResult(
            ok=True,
            mode=self._mode.value,
            value={
                "prediction": sandbox_result.value,
                "reasoning": llm_resp.text,
                "critique": critique,
            },
        )

    # ------------------------------------------------------------------
    # mode 2 — self-improvement driver (R15.4)
    # ------------------------------------------------------------------
    def improve(
        self,
        *,
        est_tokens: int = _DEFAULT_ACTION_TOKENS,
        est_compute: float = _DEFAULT_ACTION_COMPUTE,
    ) -> AgentResult:
        """Inspect Kadane's streaks + training-run history and propose improvements.

        The inspection + proposal run inside the sandbox via the allow-listed
        effect. Failures abort and preserve state; timeouts/budget fail closed.
        """
        if self._halted:
            return AgentResult(
                ok=False, mode=self._mode.value,
                error="agent halted (failed closed); Phase-1 continues without it",
                fail_closed=True,
            )
        try:
            self._require_mode(AgentMode.SELF_IMPROVEMENT)
        except SkillFailure as exc:
            return AgentResult(ok=False, mode=self._mode.value, error=str(exc))

        try:
            self.budget.check(tokens=est_tokens, compute=est_compute)
        except BudgetExceeded as exc:
            return self._fail_closed("budget_exhausted", str(exc))

        try:
            llm_resp = self.llm.complete(self._build_improvement_prompt())
        except (AgentTimeout, TimeoutError) as exc:
            return self._fail_closed("timeout", f"LLM: {exc}")
        except Exception as exc:  # noqa: BLE001 - abort action, preserve state (R15.8)
            return AgentResult(ok=False, mode=self._mode.value, error=f"LLM error: {exc}")

        code = f"result = {EFFECT_INSPECT}()"
        try:
            sandbox_result = self.execute_agent_code(code, in_sandbox=True)
        except (AgentTimeout, TimeoutError) as exc:
            return self._fail_closed("timeout", f"sandbox: {exc}")

        if not sandbox_result.ok:
            return AgentResult(
                ok=False, mode=self._mode.value,
                error=f"skill failed: {sandbox_result.error}",
            )

        self.budget.consume(tokens=max(est_tokens, llm_resp.tokens), compute=est_compute)
        metrics = sandbox_result.value or {}
        proposal = self._propose_from_metrics(metrics, llm_resp.text)
        return AgentResult(
            ok=True,
            mode=self._mode.value,
            value={"metrics": metrics, "proposal": proposal},
        )

    # ------------------------------------------------------------------
    # prompt / code rendering helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_answer_prompt(question: str, scene_ref: Any, critique: bool) -> str:
        verb = "Critique the model's answer to" if critique else "Answer"
        return f"{verb} the spatial question: {question!r} (scene={scene_ref!r})"

    @staticmethod
    def _build_improvement_prompt() -> str:
        return (
            "Inspect the Kadane's worst-streak signal and training-run history, "
            "then propose concrete self-improvement actions."
        )

    @staticmethod
    def _render_answer_code(question: str, scene_ref: Any) -> str:
        # Inputs are our own system's values; repr() yields a safe python literal.
        return (
            f"QUESTION = {question!r}\n"
            f"SCENE = {scene_ref!r}\n"
            f"result = {EFFECT_PREDICT}(question=QUESTION, scene=SCENE)"
        )

    @staticmethod
    def _propose_from_metrics(metrics: dict, reasoning: str) -> dict:
        needs = bool(metrics.get("needs_retraining"))
        return {
            "action": "trigger_validation_gated_retrain" if needs else "monitor",
            "rationale": reasoning,
            "worst_streak_severity": metrics.get("worst_streak_severity"),
        }
