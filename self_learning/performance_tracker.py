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
        cooldown_episodes: int = 20,
        plateau_patience: int = 5,
        plateau_min_delta: float = 0.01,
        sink: Optional[object] = None,
    ):
        self.window_size = window_size
        self.base_threshold = threshold
        self.adaptive_threshold = adaptive_threshold
        self.history_file = history_file
        self.cooldown_episodes = cooldown_episodes
        self.plateau_patience = plateau_patience
        self.plateau_min_delta = plateau_min_delta
        # Optional persistence sink (e.g. SupabasePersistence). None by default
        # so existing behaviour/tests are unchanged when no sink is provided.
        self.sink = sink
        
        self.predictions: list[PredictionRecord] = []
        self.scores: list[int] = []
        self._total_correct = 0
        self._total_predictions = 0
        self._retraining_count = 0
        
        # Cooldown: episodes elapsed since last retrain
        self._episodes_since_retrain: int = cooldown_episodes  # start ready
        
        # Plateau detection: track accuracy after each retrain cycle
        self._retrain_accuracy_history: list[float] = []
        self._plateau_reached = False
        
        # Load existing history if available
        if history_file and os.path.exists(history_file):
            self._load_history(history_file)
    
    def record_prediction(
        self,
        question: str,
        predicted: str,
        actual: str,
        confidence: float = 0.0,
        branch: Optional[str] = None,
        scene_id: Optional[str] = None,
    ) -> PredictionRecord:
        """
        Record a new prediction and its outcome.
        
        Args:
            question: The spatial question asked
            predicted: Model's predicted answer ('left'/'right')
            actual: The correct answer ('left'/'right')
            confidence: Model's confidence score (0-1)
            branch: Grounding branch identifier (for optional sink persistence)
            scene_id: Scene identifier (for optional sink persistence)
        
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
        self._episodes_since_retrain += 1
        if correct:
            self._total_correct += 1
        
        # Trim to window size
        if len(self.scores) > self.window_size:
            self.scores = self.scores[-self.window_size:]
        
        # Auto-save history
        if self.history_file and self._total_predictions % 50 == 0:
            self._save_history()
        
        # Optional persistence hook (never breaks the local loop).
        if self.sink is not None:
            try:
                self.sink.on_prediction(record, branch, scene_id)
            except Exception:  # noqa: BLE001 - local loop is source of truth
                pass
        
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
    
    @property
    def in_cooldown(self) -> bool:
        """Whether we are still in the cooldown period after a retrain."""
        return self._episodes_since_retrain < self.cooldown_episodes
    
    @property
    def data_plateau_reached(self) -> bool:
        """
        Whether the model has plateaued and needs more/different data.
        
        True when the last `plateau_patience` retrains haven't improved
        accuracy by more than `plateau_min_delta`.
        """
        return self._plateau_reached
    
    def should_retrain(self) -> bool:
        """
        Check if the model should be retrained based on Kadane's analysis.
        
        Returns True only if:
        1. We have enough scores
        2. The worst streak exceeds the threshold
        3. We are NOT in the cooldown period
        4. We have NOT reached a data plateau
        """
        if len(self.scores) < 5:
            return False
        
        if self.in_cooldown:
            return False
        
        if self._plateau_reached:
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
        """
        Get a snapshot of current performance metrics.
        
        When an optional persistence sink is configured, the snapshot is also
        emitted to it (never breaking the local loop).
        """
        snapshot = self._build_snapshot()
        if self.sink is not None:
            try:
                self.sink.on_snapshot(snapshot)
            except Exception:  # noqa: BLE001 - local loop is source of truth
                pass
        return snapshot
    
    def _build_snapshot(self) -> PerformanceSnapshot:
        """Build a performance snapshot without any side effects."""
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
    
    def mark_retrained(self, post_retrain_accuracy: Optional[float] = None):
        """
        Mark that retraining has occurred.
        
        Keeps the history but resets the scores window to start
        fresh evaluation of the retrained model.  Tracks accuracy
        for plateau detection.
        
        Args:
            post_retrain_accuracy: Accuracy measured after retraining on
                                   held-out data.  Used for plateau detection.
        """
        self._retraining_count += 1
        self._episodes_since_retrain = 0  # restart cooldown
        # Keep last 10 scores as a warm start
        self.scores = self.scores[-10:] if len(self.scores) > 10 else self.scores[:]
        
        # Plateau detection
        if post_retrain_accuracy is not None:
            self._retrain_accuracy_history.append(post_retrain_accuracy)
            self._check_plateau()
    
    def _check_plateau(self):
        """Check if retrain accuracy has plateaued."""
        hist = self._retrain_accuracy_history
        if len(hist) < self.plateau_patience:
            return
        
        recent = hist[-self.plateau_patience:]
        best_recent = max(recent)
        worst_recent = min(recent)
        
        # If the spread over the last N retrains is tiny, we've plateaued
        if best_recent - worst_recent < self.plateau_min_delta:
            self._plateau_reached = True
    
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
        # Use the side-effect-free builder so viewing a summary does not emit
        # a snapshot to the persistence sink.
        snapshot = self._build_snapshot()
        streak = snapshot.worst_streak
        
        lines = [
            "=== Performance Summary ===",
            f"Total Predictions: {snapshot.total_predictions}",
            f"Accuracy: {snapshot.accuracy:.2%}",
            f"Moving Avg (last 20): {snapshot.moving_avg_accuracy:.2%}",
            f"Cumulative Score: {snapshot.cumulative_score}",
            f"Retraining Count: {self._retraining_count}",
            f"In Cooldown: {self.in_cooldown} ({self._episodes_since_retrain}/{self.cooldown_episodes} episodes)",
            f"Plateau Reached: {self._plateau_reached}",
        ]
        
        if self._retrain_accuracy_history:
            lines.append(
                f"Retrain Accuracy History: "
                f"{[f'{a:.4f}' for a in self._retrain_accuracy_history[-10:]]}"
            )
        
        if streak and streak.streak_length > 0:
            lines.extend([
                f"\nWorst Streak: {streak.worst_sum} "
                f"(indices {streak.start_idx}-{streak.end_idx})",
                f"Streak Severity: {streak.severity}",
                f"Needs Retraining: {snapshot.needs_retraining}",
            ])
        
        return "\n".join(lines)
