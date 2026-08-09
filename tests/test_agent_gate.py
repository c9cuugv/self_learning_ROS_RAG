"""Tests for the Phase 1 -> Phase 2 grounding gate (Task 16, Requirement 14).

Fully offline: the held-out measurement is injected as a stub, so the gate logic
is exercised without the SIMS-VSI dataset, torch, or any network access.
"""

from agent.gate import (
    MIN_HELD_OUT_ACCURACY,
    MIN_HELD_OUT_SAMPLES,
    GateResult,
    PhaseGateError,
    require_phase2_authorized,
    verify_phase2_gate,
)


def _stub(accuracy, n):
    def measure():
        return accuracy, n
    return measure


class TestGatePassFail:
    def test_gate_passes_when_measured_accuracy_above_threshold(self):
        # R14.2 — measured accuracy > 0.60 on >=200 samples authorizes Phase 2.
        result = verify_phase2_gate("A_geometry", _stub(0.9932, 292))
        assert isinstance(result, GateResult)
        assert result.passed is True
        assert result.accuracy == 0.9932
        assert result.n == 292
        assert result.branch == "A_geometry"

    def test_gate_refuses_when_accuracy_at_or_below_threshold(self):
        # R14.1 — accuracy <= 0.60 blocks Phase 2 even on enough samples.
        at = verify_phase2_gate("A_geometry", _stub(MIN_HELD_OUT_ACCURACY, 500))
        assert at.passed is False
        below = verify_phase2_gate("A_geometry", _stub(0.55, 500))
        assert below.passed is False

    def test_gate_just_above_threshold_passes(self):
        result = verify_phase2_gate("A_geometry", _stub(0.6001, MIN_HELD_OUT_SAMPLES))
        assert result.passed is True

    def test_gate_refuses_when_sample_count_below_minimum(self):
        # R14.1/14.2 — the held-out subset must have at least 200 samples.
        result = verify_phase2_gate("A_geometry", _stub(0.99, 199))
        assert result.passed is False
        assert "at least" in result.reason

    def test_gate_exactly_min_samples_high_accuracy_passes(self):
        result = verify_phase2_gate("B_vision", _stub(0.75, MIN_HELD_OUT_SAMPLES))
        assert result.passed is True


class TestBranchC:
    def test_branch_c_blocks_phase_2_without_measuring(self):
        # R14.3 — Branch C blocks Phase 2 entirely; the measure_fn is never called.
        calls = []

        def measure():
            calls.append(1)
            return 0.99, 500

        result = verify_phase2_gate("C_ungrounded", measure)
        assert result.passed is False
        assert result.branch == "C_ungrounded"
        assert "Branch C" in result.reason
        assert calls == []  # measurement short-circuited

    def test_branch_c_documented_outcome(self):
        result = verify_phase2_gate("C_ungrounded", _stub(0.0, 0))
        assert "documented Branch C outcome" in result.reason


class TestRequireAuthorized:
    def test_require_returns_result_when_passed(self):
        result = require_phase2_authorized("A_geometry", _stub(0.99, 300))
        assert result.passed is True

    def test_require_raises_when_blocked(self):
        try:
            require_phase2_authorized("A_geometry", _stub(0.50, 300))
        except PhaseGateError as exc:
            assert "0.5" in str(exc) or "does not beat random" in str(exc)
        else:
            raise AssertionError("expected PhaseGateError")

    def test_require_raises_under_branch_c(self):
        try:
            require_phase2_authorized("C_ungrounded", _stub(0.99, 300))
        except PhaseGateError as exc:
            assert "Branch C" in str(exc)
        else:
            raise AssertionError("expected PhaseGateError under Branch C")
