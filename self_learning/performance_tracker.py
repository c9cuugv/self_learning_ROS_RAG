"""
Performance Tracker for Self-Learning Agent.

Tracks model predictions over time, maintains a rolling history of
correct/incorrect predictions, and uses Kadane's algorithm to detect
performance degradation streaks that should trigger retraining.
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import datetime

from self_learning.kadanes import (
    find_worst_streak,
    find_all_bad_streaks,
    compute_adaptive_threshold,
    StreakResult,
)


@dataclass
class PredictionRecord:
    """A single prediction with its outcome."""
    timestamp: float
    question: str
    predicted: str  # 'left' or 'right'
    actual: str     # 'left' or 'right'
    correct: bool
    score: int      # +1 or -1
    confidence: float = 0.0
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PerformanceSnapshot:
    """A snapshot of performance metrics at a point in time."""
    timestamp: float
    total_predictions: int
    correct_predictions: int
    accuracy: float
    cumulative_score: int
    moving_avg_accuracy: float
    worst_streak: Optional[StreakResult]
    needs_retraining: bool


class PerformanceTracker:
    """
    Tracks model performance and detects degradation using Kadane's algorithm.
    
    The tracker maintains a rolling window of prediction scores (+1/-1)
    and periodically runs Kadane's algorithm to detect the worst
    contiguous performance streak. When the streak exceeds a threshold,
    it signals that the model needs retraining.
    
    Usage:
        tracker = PerformanceTracker(window_size=100, threshold=-5)
        
        # After each prediction:
        tracker.record_prediction(question, predicted, actual)
        
        # Check if retraining needed:
        if tracker.should_retrain():
            streak = tracker.get_worst_streak()
            misclassified = tracker.get_misclassified_samples()
            # ... trigger retraining
    """
    
    def __init__(
        self,
        window_size: int = 200,
        threshold: int = -5,
        adaptive_threshold: bool = True,
        history_file: Optional[str] = None,
    ):
        self.window_size = window_size
        self.base_threshold = threshold
        self.adaptive_threshold = adaptive_threshold
        self.history_file = history_file
        
        self.predictions: list[PredictionRecord] = []
        self.scores: list[int] = []
        self._total_correct = 0
        self._total_predictions = 0
        self._retraining_count = 0
        
        # Load existing history if available
        if history_file and os.path.exists(history_file):
            self._load_history(history_file)
    
    def record_prediction(
        self,
        question: str,
        predicted: str,
        actual: str,
        confidence: float = 0.0,
    ) -> PredictionRecord:
        """
        Record a new prediction and its outcome.
        
        Args:
            question: The spatial question asked
            predicted: Model's predicted answer ('left'/'right')
            actual: The correct answer ('left'/'right')
            confidence: Model's confidence score (0-1)
        
        Returns:
            The recorded PredictionRecord
        """
        correct = predicted == actual
        score = 1 if correct else -1
        
        record = PredictionRecord(
            timestamp=time.time(),
            question=question,
            predicted=predicted,
            actual=actual,
            correct=correct,
            score=score,
            confidence=confidence,
        )
        
        self.predictions.append(record)
        self.scores.append(score)
        self._total_predictions += 1
        if correct:
            self._total_correct += 1
        
        # Trim to window size
        if len(self.scores) > self.window_size:
            self.scores = self.scores[-self.window_size:]
        
        # Auto-save history
        if self.history_file and self._total_predictions % 50 == 0:
            self._save_history()
        
        return record
    
    def get_worst_streak(self) -> StreakResult:
        """Get the worst performance streak in the current window."""
        if not self.scores:
            return StreakResult(
                worst_sum=0, start_idx=0, end_idx=0,
                streak_length=0, scores=[]
            )
        return find_worst_streak(self.scores)
    
    def get_all_bad_streaks(self, threshold: Optional[int] = None) -> list[StreakResult]:
        """Get all bad streaks in the current window."""
        t = threshold or self._current_threshold()
        return find_all_bad_streaks(self.scores, threshold=t)
    
    def should_retrain(self) -> bool:
        """
        Check if the model should be retrained based on Kadane's analysis.
        
        Returns True if the worst streak exceeds the threshold.
        """
        if len(self.scores) < 5:
            return False
        
        streak = self.get_worst_streak()
        threshold = self._current_threshold()
        return streak.worst_sum <= threshold
    
    def get_misclassified_samples(
        self,
        n_recent: Optional[int] = None,
    ) -> list[PredictionRecord]:
        """
        Get recent misclassified predictions for retraining.
        
        Args:
            n_recent: Number of recent predictions to consider.
                     Defaults to window_size.
        
        Returns:
            List of incorrect PredictionRecords
        """
        n = n_recent or self.window_size
        recent = self.predictions[-n:]
        return [p for p in recent if not p.correct]
    
    def get_snapshot(self) -> PerformanceSnapshot:
        """Get a snapshot of current performance metrics."""
        streak = self.get_worst_streak()
        
        # Moving average over last 20 predictions
        recent_scores = self.scores[-20:] if self.scores else []
        moving_avg = (
            sum(1 for s in recent_scores if s > 0) / len(recent_scores)
            if recent_scores else 0
        )
        
        return PerformanceSnapshot(
            timestamp=time.time(),
            total_predictions=self._total_predictions,
            correct_predictions=self._total_correct,
            accuracy=self._total_correct / self._total_predictions
                if self._total_predictions > 0 else 0,
            cumulative_score=sum(self.scores),
            moving_avg_accuracy=moving_avg,
            worst_streak=streak,
            needs_retraining=self.should_retrain(),
        )
    
    def mark_retrained(self):
        """
        Mark that retraining has occurred.
        
        Keeps the history but resets the scores window to start
        fresh evaluation of the retrained model.
        """
        self._retraining_count += 1
        # Keep last 10 scores as a warm start
        self.scores = self.scores[-10:] if len(self.scores) > 10 else self.scores[:]
    
    def _current_threshold(self) -> int:
        """Get the current threshold (possibly adaptive)."""
        if self.adaptive_threshold:
            return compute_adaptive_threshold(
                len(self.scores),
                base_threshold=self.base_threshold,
            )
        return self.base_threshold
    
    def _save_history(self):
        """Save prediction history to disk."""
        if not self.history_file:
            return
        
        os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
        
        data = {
            "total_predictions": self._total_predictions,
            "total_correct": self._total_correct,
            "retraining_count": self._retraining_count,
            "recent_scores": self.scores[-self.window_size:],
            "recent_predictions": [
                p.to_dict() for p in self.predictions[-50:]
            ],
        }
        
        with open(self.history_file, "w") as f:
            json.dump(data, f, indent=2)
    
    def _load_history(self, path: str):
        """Load prediction history from disk."""
        try:
            with open(path, "r") as f:
                data = json.load(f)
            
            self._total_predictions = data.get("total_predictions", 0)
            self._total_correct = data.get("total_correct", 0)
            self._retraining_count = data.get("retraining_count", 0)
            self.scores = data.get("recent_scores", [])
        except (json.JSONDecodeError, KeyError):
            pass  # Start fresh if file is corrupted
    
    def summary(self) -> str:
        """Return a human-readable performance summary."""
        snapshot = self.get_snapshot()
        streak = snapshot.worst_streak
        
        lines = [
            "=== Performance Summary ===",
            f"Total Predictions: {snapshot.total_predictions}",
            f"Accuracy: {snapshot.accuracy:.2%}",
            f"Moving Avg (last 20): {snapshot.moving_avg_accuracy:.2%}",
            f"Cumulative Score: {snapshot.cumulative_score}",
            f"Retraining Count: {self._retraining_count}",
        ]
        
        if streak and streak.streak_length > 0:
            lines.extend([
                f"\nWorst Streak: {streak.worst_sum} "
                f"(indices {streak.start_idx}-{streak.end_idx})",
                f"Streak Severity: {streak.severity}",
                f"Needs Retraining: {snapshot.needs_retraining}",
            ])
        
        return "\n".join(lines)
