"""Tests for Performance Tracker."""

import pytest
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from self_learning.performance_tracker import PerformanceTracker


class TestPerformanceTracker:
    """Test the performance tracking system."""
    
    def setup_method(self):
        self.tracker = PerformanceTracker(
            window_size=50,
            threshold=-5,
            adaptive_threshold=False,
        )
    
    def test_record_correct_prediction(self):
        record = self.tracker.record_prediction(
            question="test question",
            predicted="left",
            actual="left",
        )
        assert record.correct is True
        assert record.score == 1
    
    def test_record_wrong_prediction(self):
        record = self.tracker.record_prediction(
            question="test question",
            predicted="left",
            actual="right",
        )
        assert record.correct is False
        assert record.score == -1
    
    def test_should_not_retrain_initially(self):
        """Shouldn't retrain with too few predictions."""
        self.tracker.record_prediction("q", "left", "right")
        assert not self.tracker.should_retrain()
    
    def test_should_retrain_after_bad_streak(self):
        """Should trigger retraining after hitting threshold."""
        # Add some good predictions first
        for _ in range(5):
            self.tracker.record_prediction("q", "left", "left")
        
        # Add a bad streak exceeding threshold
        for _ in range(6):
            self.tracker.record_prediction("q", "left", "right")
        
        assert self.tracker.should_retrain()
    
    def test_should_not_retrain_after_recovery(self):
        """Should not retrain if model recovers."""
        # Bad streak
        for _ in range(3):
            self.tracker.record_prediction("q", "left", "right")
        
        # Recovery
        for _ in range(10):
            self.tracker.record_prediction("q", "left", "left")
        
        # The worst streak is only -3, which is above -5 threshold
        assert not self.tracker.should_retrain()
    
    def test_get_snapshot_accuracy(self):
        # 7 correct, 3 wrong = 70% accuracy
        for _ in range(7):
            self.tracker.record_prediction("q", "left", "left")
        for _ in range(3):
            self.tracker.record_prediction("q", "left", "right")
        
        snapshot = self.tracker.get_snapshot()
        assert abs(snapshot.accuracy - 0.7) < 0.01
    
    def test_get_misclassified(self):
        self.tracker.record_prediction("q1", "left", "left")
        self.tracker.record_prediction("q2", "left", "right")
        self.tracker.record_prediction("q3", "right", "right")
        self.tracker.record_prediction("q4", "right", "left")
        
        misclassified = self.tracker.get_misclassified_samples()
        assert len(misclassified) == 2
        assert all(not m.correct for m in misclassified)
    
    def test_mark_retrained_resets_window(self):
        for _ in range(20):
            self.tracker.record_prediction("q", "left", "right")
        
        self.tracker.mark_retrained()
        
        # After retraining, window should be mostly reset
        assert len(self.tracker.scores) <= 10
    
    def test_window_trimming(self):
        """Scores should be trimmed to window size."""
        for i in range(100):
            self.tracker.record_prediction("q", "left", "left")
        
        assert len(self.tracker.scores) <= self.tracker.window_size
    
    def test_persistence(self):
        """Test save and load history."""
        with tempfile.NamedTemporaryFile(
            suffix=".json", delete=False
        ) as f:
            hist_file = f.name
        
        try:
            tracker = PerformanceTracker(
                window_size=50, threshold=-5,
                history_file=hist_file,
            )
            
            for _ in range(60):
                tracker.record_prediction("q", "left", "left")
            
            # Create new tracker from same file
            tracker2 = PerformanceTracker(
                window_size=50, threshold=-5,
                history_file=hist_file,
            )
            
            assert tracker2._total_predictions > 0
        finally:
            os.unlink(hist_file)
    
    def test_summary_string(self):
        for _ in range(10):
            self.tracker.record_prediction("q", "left", "left")
        
        summary = self.tracker.summary()
        assert "Performance Summary" in summary
        assert "Accuracy" in summary
