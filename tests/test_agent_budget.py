"""Tests for AgentBudget and adapter fail-closed behaviour (Task 18, R16).

Fully offline: uses the injected fakes; no LLM/sandbox/network calls.
"""

import pytest

from agent.budget import AgentBudget, BudgetExceeded
from agent.gate import GateResult
from agent.prime_adapter import (
    AgentMode,
    FailClosedEvent,
    FakeLLMClient,
    FakePrimeAgentHarness,
    FakeSandbox,
    OutOfSandboxExecution,
    PrimeAgentAdapter,
)


def _passed_gate():
    return GateResult(passed=True, accuracy=0.99, n=292, branch="A_geometry",
                      reason="test gate")


def _scoped_config():
    return {"scoped_api_key": "scoped-abc", "allowed_operations": ["predict", "read_metrics"]}


def _model_tool(question, scene):
    return {"predicted": "left", "confidence": 0.9}


# ---------------------------------------------------------------------------
# AgentBudget unit behaviour (R16.1, R16.4)
# ---------------------------------------------------------------------------
class TestAgentBudget:
    def test_reject_before_execute_retains_totals(self):
        # R16.4 — reject BEFORE execution and keep the window totals intact.
        b = AgentBudget(max_tokens=100, max_compute_spend=10.0)
        b.consume(tokens=80, compute=8.0)
        with pytest.raises(BudgetExceeded):
            b.check(tokens=30)          # 80 + 30 > 100 -> rejected before execution
        assert b.tokens_used == 80      # totals retained, nothing consumed by check
        assert b.compute_used == 8.0

    def test_compute_cap_enforced(self):
        b = AgentBudget(max_tokens=1000, max_compute_spend=5.0)
        b.consume(compute=4.0)
        with pytest.raises(BudgetExceeded) as ei:
            b.check(compute=2.0)
        assert ei.value.resource == "compute"

    def test_would_exceed_and_remaining(self):
        b = AgentBudget(max_tokens=100, max_compute_spend=10.0)
        b.consume(tokens=90)
        assert b.would_exceed(tokens=20) is True
        assert b.would_exceed(tokens=10) is False
        assert b.remaining_tokens == 10

    def test_within_budget_check_passes_and_consume_accumulates(self):
        b = AgentBudget(max_tokens=100, max_compute_spend=10.0)
        b.check(tokens=50, compute=5.0)  # no raise
        b.consume(tokens=50, compute=5.0)
        assert b.tokens_used == 50
        assert b.is_exhausted() is False

    def test_reset_window_clears_totals(self):
        b = AgentBudget(max_tokens=100, max_compute_spend=10.0, window="w1")
        b.consume(tokens=100)
        assert b.is_exhausted() is True
        b.reset_window("w2")
        assert b.tokens_used == 0
        assert b.window == "w2"

    def test_negative_limits_rejected(self):
        with pytest.raises(ValueError):
            AgentBudget(max_tokens=-1, max_compute_spend=1.0)


# ---------------------------------------------------------------------------
# adapter budget reject-before-execute (R16.4)
# ---------------------------------------------------------------------------
class TestAdapterBudgetRejection:
    def _adapter(self, budget):
        return PrimeAgentAdapter(
            harness=FakePrimeAgentHarness(),
            llm=FakeLLMClient(reply="reasoning", tokens=1),
            sandbox=FakeSandbox(),
            budget=budget,
            sandbox_config=_scoped_config(),
            gate=_passed_gate(),
            model_tool=_model_tool,
        )

    def test_over_budget_activity_rejected_before_execution(self):
        budget = AgentBudget(max_tokens=1, max_compute_spend=0.5)
        adapter = self._adapter(budget)
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.answer("q", {"scene": 1}, est_tokens=5, est_compute=5.0)
        assert result.ok is False
        assert result.fail_closed is True
        # The model tool and LLM were never charged; totals retained at zero.
        assert budget.tokens_used == 0
        assert budget.compute_used == 0.0

    def test_budget_exhaustion_records_operator_visible_event(self):
        budget = AgentBudget(max_tokens=1, max_compute_spend=0.5)
        adapter = self._adapter(budget)
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        adapter.answer("q", {"scene": 1}, est_tokens=5, est_compute=5.0)
        events = adapter.fail_closed_events
        assert len(events) == 1
        assert isinstance(events[0], FailClosedEvent)
        assert events[0].trigger == "budget_exhausted"


# ---------------------------------------------------------------------------
# fail-closed on timeout + Phase-1 continuity (R16.2, R16.3)
# ---------------------------------------------------------------------------
class TestFailClosed:
    def _adapter(self, *, llm=None, sandbox=None):
        return PrimeAgentAdapter(
            harness=FakePrimeAgentHarness(),
            llm=llm or FakeLLMClient(),
            sandbox=sandbox or FakeSandbox(),
            budget=AgentBudget(max_tokens=1000, max_compute_spend=1000.0),
            sandbox_config=_scoped_config(),
            gate=_passed_gate(),
            model_tool=_model_tool,
        )

    def test_llm_timeout_fails_closed(self):
        adapter = self._adapter(llm=FakeLLMClient(raise_timeout=True))
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.answer("q", {"scene": 1})
        assert result.fail_closed is True
        assert adapter.is_halted is True
        assert adapter.fail_closed_events[0].trigger == "timeout"

    def test_sandbox_timeout_fails_closed(self):
        adapter = self._adapter(sandbox=FakeSandbox(raise_timeout=True))
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.answer("q", {"scene": 1})
        assert result.fail_closed is True
        assert adapter.fail_closed_events[0].trigger == "timeout"

    def test_halted_agent_stops_all_activity(self):
        adapter = self._adapter(llm=FakeLLMClient(raise_timeout=True))
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        adapter.answer("q", {"scene": 1})           # trips the halt
        second = adapter.answer("q2", {"scene": 2})  # subsequent activity halted
        assert second.ok is False
        assert second.fail_closed is True

    def test_phase1_continuity_adapter_failure_never_raises_into_phase1(self):
        # Phase-1 continuity: a failed-closed adapter returns an error indication
        # and never raises, so a Phase-1 call path (the model tool) is unaffected.
        adapter = self._adapter(llm=FakeLLMClient(raise_timeout=True))
        adapter.activate_mode(AgentMode.ANSWERER_CRITIC)
        result = adapter.answer("q", {"scene": 1})  # must not raise
        assert result.ok is False
        # Phase-1 model tool still callable directly, unaffected by the agent.
        assert _model_tool(question="q", scene={"scene": 1})["predicted"] == "left"
