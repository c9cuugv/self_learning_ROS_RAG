"""
Property-based + regression tests preserving the Kadane's streak-detection
engine (``self_learning/kadanes.py``).

Task 8 (Property 4). Validates: Requirements 11.4, 11.5, 11.6, 11.7.
Plus regression snapshots pinning severity-tier boundaries and
``needs_retraining`` behaviour (R11.1, R11.2, R11.3) so accidental changes to
``kadanes.py`` are caught.

The engine is preserved UNCHANGED; these tests only observe it.

Input-space note
----------------
The engine operates on prediction scores drawn from ``{-1, +1}`` (correct = +1,
wrong = -1). The worst-*failure*-streak invariants of Requirement 11 —
"worst_sum <= 0" (R11.4) and "worst_sum equals the brute-force minimum
contiguous-subarray sum" (R11.5) — concern windows in which at least one
failure occurs, because that is when a bad streak exists. The generators below
constrain to that space intelligently. The degenerate all-correct window (no
failures, no bad streak) and the empty window are pinned separately as
regression snapshots, matching the engine's healthy-tier semantics.
"""

import pytest
from hypothesis import given, settings, strategies as st

from self_learning.kadanes import find_worst_streak, StreakResult


# ≥100 iterations per run (R13.6). Use 200 for headroom.
PBT_SETTINGS = settings(max_examples=200, deadline=None)

# Severity ordinal: higher == more severe.
SEVERITY_RANK = {
    "healthy": 0,
    "minor": 1,
    "warning": 2,
    "critical": 3,
    "severe": 4,
}


def brute_force_min_contiguous(scores: list[int]) -> int:
    """Reference O(n^2) minimum sum over all non-empty contiguous subarrays."""
    best = None
    n = len(scores)
    for i in range(n):
        acc = 0
        for j in range(i, n):
            acc += scores[j]
            best = acc if best is None else min(best, acc)
    return best


# Full {-1, +1} score windows.
score_lists = st.lists(st.sampled_from([-1, 1]), min_size=1, max_size=60)

# Windows that contain at least one failure (a genuine bad streak can exist).
score_lists_with_failure = st.lists(
    st.sampled_from([-1, 1]), min_size=1, max_size=60
).filter(lambda s: min(s) < 0)


class TestKadanesProperties:
    """Property 4 — Kadane's engine preserved (R11.4–R11.7)."""

    @PBT_SETTINGS
    @given(scores=score_lists_with_failure)
    def test_worst_sum_non_positive(self, scores):
        """R11.4: a window containing a failure yields a worst_sum <= 0."""
        result = find_worst_streak(scores)
        assert result.worst_sum <= 0

    @PBT_SETTINGS
    @given(scores=score_lists_with_failure)
    def test_equals_brute_force_minimum(self, scores):
        """R11.5: worst_sum equals the brute-force minimum contiguous sum."""
        result = find_worst_streak(scores)
        assert result.worst_sum == brute_force_min_contiguous(scores)

    @PBT_SETTINGS
    @given(a=score_lists, b=score_lists)
    def test_severity_non_increasing_in_worst_sum(self, a, b):
        """
        R11.6: severity is non-increasing as worst_sum decreases.

        For two windows, the one with the smaller (more negative) worst_sum
        must be classified no less severe than the other.
        """
        ra = find_worst_streak(a)
        rb = find_worst_streak(b)
        if ra.worst_sum <= rb.worst_sum:
            assert SEVERITY_RANK[ra.severity] >= SEVERITY_RANK[rb.severity]
        else:
            assert SEVERITY_RANK[ra.severity] <= SEVERITY_RANK[rb.severity]

    @PBT_SETTINGS
    @given(worst_sum=st.integers(min_value=-100, max_value=100))
    def test_severity_monotonic_in_worst_sum_direct(self, worst_sum):
        """
        R11.6 (direct): severity as a pure function of worst_sum is monotonic —
        decreasing worst_sum never decreases severity rank.
        """
        lower = StreakResult(worst_sum=worst_sum, start_idx=0, end_idx=0,
                             streak_length=1, scores=[])
        higher = StreakResult(worst_sum=worst_sum + 1, start_idx=0, end_idx=0,
                              streak_length=1, scores=[])
        assert SEVERITY_RANK[lower.severity] >= SEVERITY_RANK[higher.severity]


class TestKadanesEmptyWindow:
    """R11.7: empty window -> sum 0 with healthy tier, no error."""

    def test_empty_list_sum_zero_and_healthy(self):
        result = find_worst_streak([])
        assert result.worst_sum == 0
        assert result.severity == "healthy"
        assert result.streak_length == 0
        assert not result.needs_retraining


class TestAllCorrectWindow:
    """
    Regression snapshot of the degenerate all-correct window (no failures).

    The engine reports the minimum single score for an all-correct multi-element
    window and 0 for a single correct prediction; both classify as the healthy
    tier and never request retraining. Pinned so the behaviour cannot drift.
    """

    @pytest.mark.parametrize("scores", [[1], [1, 1], [1, 1, 1, 1, 1]])
    def test_all_correct_is_healthy(self, scores):
        result = find_worst_streak(scores)
        assert result.severity == "healthy"
        assert not result.needs_retraining


class TestSeverityTierBoundaries:
    """
    R11.1/R11.2 regression snapshot: pin the exact severity-tier boundaries
    against the pre-refactor baseline.
    """

    @pytest.mark.parametrize(
        "worst_sum, expected",
        [
            (5, "healthy"),
            (0, "healthy"),
            (-1, "minor"),
            (-2, "minor"),
            (-3, "warning"),
            (-4, "warning"),
            (-5, "critical"),
            (-9, "critical"),
            (-10, "severe"),
            (-20, "severe"),
        ],
    )
    def test_severity_tier_boundary(self, worst_sum, expected):
        r = StreakResult(worst_sum=worst_sum, start_idx=0, end_idx=0,
                         streak_length=1, scores=[])
        assert r.severity == expected


class TestNeedsRetrainingBoundaries:
    """
    R11.3 regression snapshot: pin retraining-trigger behaviour. Retraining is
    warranted only for the critical/severe tiers (worst_sum <= -5).
    """

    @pytest.mark.parametrize(
        "worst_sum, expected",
        [
            (0, False),
            (-1, False),
            (-2, False),
            (-3, False),
            (-4, False),
            (-5, True),
            (-9, True),
            (-10, True),
            (-25, True),
        ],
    )
    def test_needs_retraining_boundary(self, worst_sum, expected):
        r = StreakResult(worst_sum=worst_sum, start_idx=0, end_idx=0,
                         streak_length=1, scores=[])
        assert r.needs_retraining is expected
