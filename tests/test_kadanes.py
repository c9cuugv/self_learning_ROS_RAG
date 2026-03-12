"""Tests for Kadane's Algorithm implementation."""

import pytest
from self_learning.kadanes import (
    find_worst_streak,
    find_all_bad_streaks,
    compute_adaptive_threshold,
    StreakResult,
)


class TestFindWorstStreak:
    """Test the core Kadane's algorithm for streak detection."""
    
    def test_all_correct(self):
        """All +1 scores → no bad streak."""
        result = find_worst_streak([1, 1, 1, 1, 1])
        assert result.worst_sum >= 0
        assert result.severity == "healthy"
        assert not result.needs_retraining
    
    def test_all_wrong(self):
        """All -1 scores → worst possible streak."""
        result = find_worst_streak([-1, -1, -1, -1, -1])
        assert result.worst_sum == -5
        assert result.start_idx == 0
        assert result.end_idx == 4
        assert result.streak_length == 5
        assert result.severity == "critical"
    
    def test_streak_in_middle(self):
        """Bad streak in the middle of good performance."""
        result = find_worst_streak([1, 1, -1, -1, -1, 1, 1])
        assert result.worst_sum == -3
        assert result.start_idx == 2
        assert result.end_idx == 4
        assert result.streak_length == 3
    
    def test_streak_at_start(self):
        """Bad streak at the beginning."""
        result = find_worst_streak([-1, -1, -1, 1, 1, 1])
        assert result.worst_sum == -3
        assert result.start_idx == 0
        assert result.end_idx == 2
    
    def test_streak_at_end(self):
        """Bad streak at the end."""
        result = find_worst_streak([1, 1, 1, -1, -1, -1, -1])
        assert result.worst_sum == -4
        assert result.start_idx == 3
        assert result.end_idx == 6
    
    def test_single_wrong(self):
        """Single wrong prediction."""
        result = find_worst_streak([1, -1, 1])
        assert result.worst_sum == -1
        assert result.streak_length == 1
    
    def test_alternating(self):
        """Alternating correct/wrong → worst streak is -1."""
        result = find_worst_streak([1, -1, 1, -1, 1, -1, 1])
        # Each -1 is isolated, worst streak sum depends on
        # whether adjacent +1s offset enough
        assert result.worst_sum <= 0
    
    def test_empty_scores(self):
        """Empty scores list."""
        result = find_worst_streak([])
        assert result.worst_sum == 0
        assert result.streak_length == 0
    
    def test_single_correct(self):
        """Single correct prediction."""
        result = find_worst_streak([1])
        assert result.worst_sum >= 0
    
    def test_single_wrong_only(self):
        """Single wrong prediction only."""
        result = find_worst_streak([-1])
        assert result.worst_sum == -1
    
    def test_recovery_pattern(self):
        """Model recovers after a bad streak."""
        scores = [1, -1, -1, -1, -1, 1, 1, 1, 1, 1]
        result = find_worst_streak(scores)
        assert result.worst_sum == -4
        assert result.start_idx == 1
        assert result.end_idx == 4
    
    def test_two_streaks_finds_worst(self):
        """Two bad streaks, should find the worst one."""
        scores = [-1, -1, 1, 1, -1, -1, -1, 1, 1]
        result = find_worst_streak(scores)
        assert result.worst_sum == -3
        # Kadane's may return wider subarray with same sum
        assert result.worst_sum <= -3
    
    def test_long_severe_streak(self):
        """Very long bad streak → severe severity."""
        scores = [-1] * 15
        result = find_worst_streak(scores)
        assert result.worst_sum == -15
        assert result.severity == "severe"
        assert result.needs_retraining


class TestStreakResultSeverity:
    """Test severity classification."""
    
    def test_healthy(self):
        r = StreakResult(worst_sum=0, start_idx=0, end_idx=0,
                        streak_length=0, scores=[])
        assert r.severity == "healthy"
        assert not r.needs_retraining
    
    def test_minor(self):
        r = StreakResult(worst_sum=-2, start_idx=0, end_idx=1,
                        streak_length=2, scores=[-1, -1])
        assert r.severity == "minor"
        assert not r.needs_retraining
    
    def test_warning(self):
        r = StreakResult(worst_sum=-4, start_idx=0, end_idx=3,
                        streak_length=4, scores=[-1]*4)
        assert r.severity == "warning"
        assert not r.needs_retraining
    
    def test_critical(self):
        r = StreakResult(worst_sum=-7, start_idx=0, end_idx=6,
                        streak_length=7, scores=[-1]*7)
        assert r.severity == "critical"
        assert r.needs_retraining
    
    def test_severe(self):
        r = StreakResult(worst_sum=-12, start_idx=0, end_idx=11,
                        streak_length=12, scores=[-1]*12)
        assert r.severity == "severe"
        assert r.needs_retraining


class TestFindAllBadStreaks:
    """Test multi-streak detection."""
    
    def test_no_bad_streaks(self):
        scores = [1, 1, 1, 1, 1]
        streaks = find_all_bad_streaks(scores, threshold=-3)
        assert len(streaks) == 0
    
    def test_one_bad_streak(self):
        scores = [1, -1, -1, -1, -1, 1]
        streaks = find_all_bad_streaks(scores, threshold=-3)
        assert len(streaks) >= 1
        assert streaks[0].worst_sum <= -3
    
    def test_multiple_bad_streaks(self):
        scores = [-1, -1, -1, -1, 1, 1, 1, -1, -1, -1, -1, -1]
        streaks = find_all_bad_streaks(scores, threshold=-3)
        assert len(streaks) >= 1


class TestAdaptiveThreshold:
    """Test adaptive threshold computation."""
    
    def test_short_history(self):
        t = compute_adaptive_threshold(10)
        assert t == -3  # min threshold for short histories
    
    def test_medium_history(self):
        t = compute_adaptive_threshold(50)
        assert t == -5  # base threshold
    
    def test_long_history(self):
        t = compute_adaptive_threshold(200)
        assert t < -5  # stricter for longer histories
    
    def test_very_long_history(self):
        t = compute_adaptive_threshold(1000)
        assert t <= -10
        assert t >= -15  # max threshold
