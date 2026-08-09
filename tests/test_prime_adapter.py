"""Tests for the Prime Agent adapter (Task 17, Requirement 15).

Fully offline: the external harness, LLM, and sandbox are injected fakes and the
Phase-1 model is an injected callable. No LLM / sandbox / network calls occur and
``prime-agent`` is never imported.
"""

import pytest

from agent.budget import AgentBudget
from agent.gate import GateResult, PhaseGateError
from agent.prime_adapter import (
    EFFECT_PREDICT,
    SKILL_ANSWER,
    SKILL_CRITIQUE,
    SKILL_IMPROVE,
    AgentMode,
    FakeLLMClient,
    FakePrimeAgentHarness,
    FakeSandbox,
    OutOfSandboxExecution,
    PrimeAgentAdapter,
    ScopedCredentialError,
    validate_sandbox_credentials,
)


# ---------------------------------------------------------------------------
# helpers / fakes
# ---------------------------------------------------------------------------
def _passed_gate():
    return GateResult(passed=True, accuracy=0.99, n=292, branch="A_geometry",
                      reason="test gate")


def _scoped_config():
    return {"scoped_api_key": "scoped-abc", "allowed_operations": ["predict", "read_metrics"]}


class RecordingModelTool:
    """Injected Phase-1 model tool that records how it was called."""

    def __init__(self, answer="left", confidence=0.87):
        self.calls = []
        self._answer = answer
        self._confidence = confidence

    def __call__(self, question, scene):
        self.calls.append({"question": question, "scene": scene})
        return {"predicted": self._answer, "confidence": self._confidence}


class FakeMetricsProvider:
    """Injected provider of Kadane's streak scores + training-run history."""

    def __init__(self, scores, history):
        self._scores = scores
        self._history = history
        self.scores_reads = 0
        self.history_reads = 0

    def prediction_scores(self):
        self.scores_reads += 1
        return self._scores

    def training_run_history(self):
        self.history_reads += 1
        return self._history


def _make_adapter(*, model_tool=None, metrics_provider=None, sandbox=None, llm=None):
    return PrimeAgentAdapter(
        harness=FakePrimeAgentHarness(),
        llm=llm or FakeLLMClient(reply="reasoning", tokens=2),
        sandbox=sandbox or FakeSandbox(),
        budget=AgentBudget(
            max_tokens=10_000, max_compute_spend=10_000.0
        ),
        sandbox_config=_scoped_config(),
        gate=_passed_gate(),
        model_tool=model_tool,
        metrics_provider=metrics_provider,
    )


# ---------------------------------------------------------------------------
# gate enforcement at construction (R14 wiring into Phase 2 entrypoint)
# ---------------------------------------------------------------------------
class TestConstructionGate:
    def test_refuses_construction_when_gate_not_passed(self):
        blocked = GateResult(passed=False, accuracy=0.5, n=300,
                             branch="A_geometry", reason="does not beat random")
        with pytest.raises(PhaseGateError):
            PrimeAgentAdapter(
                harness=FakePrimeAgentHarness(),
                llm=FakeLLMClient(),
                sandbox=FakeSandbox(),
                budget=AgentBudget(1, 1.0),
                sandbox_config=_scoped_config(),
                gate=blocked,
            )

    def test_constructs_when_gate_passed(self):
        adapter = _make_adapter(model_tool=RecordingModelTool())
        assert adapter.active_mode is AgentMode.IDLE


# ---------------------------------------------------------------------------
# skills registered as Python code in the persistent kernel (R15.7)
# ---------------------------------------------------------------------------
class TestSkillRegistration:
    def test_three_skills_registered_as_code(self):
        harness = FakePrimeAgentHarness()
        PrimeAgentAdapter(
            harness=harness,
            llm=FakeLLMClient(),
            sandbox=FakeSandbox(),
            budget=AgentBudget(100, 100.0),
            sandbox_config=_scoped_config(),
            gate=_passed_gate(),
            model_tool=RecordingModelTool(),
        )
        assert set(harness.registered_skills()) == {SKILL_ANSWER, SKILL_CRITIQUE, SKILL_IMPROVE}
        # Skills are Python code strings, not opaque handles.
        assert EFFECT_PREDICT in harness.skill_code(SKILL_ANSWER)


# ---------------------------------------------------------------------------
# single active mode (R15.2)
# ---------------------------------------------------------------------------
class TestSingleActiveMode:
    def test_only_one_mode_active_at_a_time(self):
        adapter = _make_adapter(model_tool=RecordingModelTool())
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        assert adapter.active_mode is AgentMode.ANSWERER_CRITIC
        adapter.activate_mode(AgentMode.SELF_IMPROVEMENT)
        assert adapter.active_mode is AgentMode.SELF_IMPROVEMENT  # replaced, not added

    def test_answer_rejected_when_answerer_mode_not_active(self):
        adapter = _make_adapter(model_tool=RecordingModelTool(),
                                metrics_provider=FakeMetricsProvider([1, -1], []))
        adapter.activate_mode(AgentMode.SELF_IMPROVEMENT)
        result = adapter.answer("q", {"scene": 1})
        assert result.ok is False
        assert "not active" in result.error

    def test_improve_rejected_when_self_improvement_mode_not_active(self):
        adapter = _make_adapter(model_tool=RecordingModelTool(),
                                metrics_provider=FakeMetricsProvider([1, -1], []))
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.improve()
        assert result.ok is False
        assert "not active" in result.error


# ---------------------------------------------------------------------------
# answerer mode calls the injected model tool inside the sandbox (R15.3, R15.5)
# ---------------------------------------------------------------------------
class TestAnswererMode:
    def test_answer_calls_injected_model_tool(self):
        tool = RecordingModelTool(answer="right", confidence=0.91)
        sandbox = FakeSandbox()
        adapter = _make_adapter(model_tool=tool, sandbox=sandbox)
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.answer("is the chair left or right?", {"scene_id": "s1"})
        assert result.ok is True
        assert result.value["prediction"] == {"predicted": "right", "confidence": 0.91}
        # The model tool was invoked with our question.
        assert tool.calls[0]["question"] == "is the chair left or right?"
        # And the action ran INSIDE the sandbox (R15.5).
        assert len(sandbox.executed_code) == 1
        assert EFFECT_PREDICT in sandbox.executed_code[0]

    def test_critique_mode_uses_model_tool(self):
        tool = RecordingModelTool()
        adapter = _make_adapter(model_tool=tool)
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.answer("q", {"scene": 1}, critique=True)
        assert result.ok is True
        assert result.value["critique"] is True
        assert len(tool.calls) == 1


# ---------------------------------------------------------------------------
# self-improvement inspects streaks + training-run history (R15.4)
# ---------------------------------------------------------------------------
class TestSelfImprovementMode:
    def test_improve_inspects_streaks_and_history(self):
        # A bad streak should surface as needing retraining.
        provider = FakeMetricsProvider(
            scores=[1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            history=[{"accepted": True, "post_val_accuracy": 0.7},
                     {"accepted": False, "post_val_accuracy": 0.65}],
        )
        adapter = _make_adapter(model_tool=RecordingModelTool(), metrics_provider=provider)
        adapter.activate_mode(AgentMode.SELF_IMPROVEMENT)
        result = adapter.improve()
        assert result.ok is True
        metrics = result.value["metrics"]
        assert metrics["training_runs_inspected"] == 2
        assert metrics["worst_streak_sum"] < 0
        assert provider.scores_reads == 1
        assert provider.history_reads == 1
        # A severe streak drives a concrete retrain proposal.
        assert result.value["proposal"]["action"] == "trigger_validation_gated_retrain"

    def test_improve_runs_inside_sandbox(self):
        provider = FakeMetricsProvider(scores=[1, 1, 1], history=[])
        sandbox = FakeSandbox()
        adapter = _make_adapter(model_tool=RecordingModelTool(),
                                metrics_provider=provider, sandbox=sandbox)
        adapter.activate_mode(AgentMode.SELF_IMPROVEMENT)
        result = adapter.improve()
        assert result.ok is True
        assert len(sandbox.executed_code) == 1  # inspection ran in the sandbox


# ---------------------------------------------------------------------------
# sandbox-only execution + allow-listed effect boundary (R15.5, R15.6, R16.6)
# ---------------------------------------------------------------------------
class TestSandboxBoundary:
    def test_out_of_sandbox_execution_rejected(self):
        adapter = _make_adapter(model_tool=RecordingModelTool())
        with pytest.raises(OutOfSandboxExecution):
            adapter.execute_agent_code("result = 1", in_sandbox=False)

    def test_direct_external_mutation_blocked_by_allowlist(self):
        # Code that reaches outside the allow-list (e.g. importing os) fails in
        # the restricted sandbox namespace, so direct mutation is impossible.
        adapter = _make_adapter(model_tool=RecordingModelTool())
        result = adapter.execute_agent_code("import os; os.system('echo hi')")
        assert result.ok is False
        assert result.error  # NameError/ImportError inside restricted namespace

    def test_allowlisted_effect_is_available_in_sandbox(self):
        tool = RecordingModelTool()
        adapter = _make_adapter(model_tool=tool)
        # Only the allow-listed effect name resolves inside the sandbox.
        result = adapter.execute_agent_code(
            f"result = {EFFECT_PREDICT}(question='q', scene=1)"
        )
        assert result.ok is True
        assert result.value == {"predicted": "left", "confidence": 0.87}


# ---------------------------------------------------------------------------
# failure aborts action and preserves state (R15.8)
# ---------------------------------------------------------------------------
class TestFailurePreservesState:
    def test_skill_failure_aborts_and_preserves_state(self):
        # model_tool raises -> the sandbox run fails -> action aborts, state kept.
        def boom(question, scene):
            raise RuntimeError("tool exploded")

        budget = AgentBudget(
            max_tokens=1000, max_compute_spend=1000.0
        )
        adapter = PrimeAgentAdapter(
            harness=FakePrimeAgentHarness(),
            llm=FakeLLMClient(reply="r", tokens=1),
            sandbox=FakeSandbox(),
            budget=budget,
            sandbox_config=_scoped_config(),
            gate=_passed_gate(),
            model_tool=boom,
        )
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.answer("q", {"scene": 1})
        assert result.ok is False
        assert "skill failed" in result.error
        # State preserved: not halted, mode unchanged, no consumption recorded.
        assert adapter.is_halted is False
        assert adapter.active_mode is AgentMode.ANSWERER_CRITIC
        assert budget.tokens_used == 0


# ---------------------------------------------------------------------------
# scoped credentials — no production DB write creds in the sandbox (R16.7)
# ---------------------------------------------------------------------------
class TestScopedCredentials:
    def test_validate_accepts_scoped_config(self):
        validate_sandbox_credentials(_scoped_config())  # no raise

    def test_rejects_production_db_write_creds(self):
        bad = {
            "scoped_api_key": "scoped-abc",
            "allowed_operations": ["predict"],
            "supabase_service_role_key": "super-secret-write-key",
        }
        with pytest.raises(ScopedCredentialError):
            validate_sandbox_credentials(bad)

    def test_rejects_database_url(self):
        bad = {
            "scoped_api_key": "scoped-abc",
            "allowed_operations": ["predict"],
            "database_url": "postgres://user:pw@prod/db",
        }
        with pytest.raises(ScopedCredentialError):
            validate_sandbox_credentials(bad)

    def test_requires_scoped_key(self):
        with pytest.raises(ScopedCredentialError):
            validate_sandbox_credentials({"allowed_operations": ["predict"]})

    def test_requires_operation_allowlist(self):
        with pytest.raises(ScopedCredentialError):
            validate_sandbox_credentials({"scoped_api_key": "k"})

    def test_adapter_construction_rejects_bad_sandbox_config(self):
        bad = {
            "scoped_api_key": "scoped-abc",
            "allowed_operations": ["predict"],
            "db_write_url": "postgres://prod",
        }
        with pytest.raises(ScopedCredentialError):
            PrimeAgentAdapter(
                harness=FakePrimeAgentHarness(),
                llm=FakeLLMClient(),
                sandbox=FakeSandbox(),
                budget=AgentBudget(1, 1.0),
                sandbox_config=bad,
                gate=_passed_gate(),
                model_tool=RecordingModelTool(),
            )
