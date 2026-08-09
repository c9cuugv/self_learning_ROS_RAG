"""
Tests for retrainer -> persistence sink wiring (self_learning/retrainer.py).

Task 12.1. Validates: Requirements 12.1, 12.2, 12.3 (emission of the completed
training run; the validation-gate decision logic itself is unchanged).

Runs fully offline with fake model/retriever and a mock sink — no torch,
sentence-transformers, supabase, or network.
"""

from types import SimpleNamespace

import pytest

from self_learning.retrainer import SelfLearningRetrainer
from self_learning.performance_tracker import PerformanceTracker
from self_learning.kadanes import StreakResult
from self_learning.supabase_sink import SupabasePersistence


class FakeModel:
    """Model stub honouring evaluate/fine_tune/save/load contracts."""

    def __init__(self, acc: float = 0.6):
        self.acc = acc
        self.saved = 0
        self.loaded = 0

    def evaluate(self, samples):
        return {"accuracy": self.acc}

    def fine_tune(self, samples, learning_rate=0.0005):
        # Simulate an improvement so the checkpoint is accepted.
        self.acc = 0.7
        return {"fine_tune_accuracy": 0.7, "fine_tune_samples": len(samples)}

    def save(self, path):
        self.saved += 1

    def load(self, path):
        self.loaded += 1


class FakeRetriever:
    def retrieve(self, question, top_k=5):
        return []  # no RAG neighbours needed for the emission test


class RecordingSink:
    def __init__(self):
        self.training_runs = []

    def on_training_run(self, log_entry):
        self.training_runs.append(log_entry)


def _tracker_with_misclassifications() -> PerformanceTracker:
    tracker = PerformanceTracker(window_size=50, adaptive_threshold=False)
    for i in range(6):
        tracker.record_prediction(f"q{i}", "left", "right")  # all wrong
    return tracker


def _critical_streak() -> StreakResult:
    return StreakResult(worst_sum=-6, start_idx=0, end_idx=5,
                        streak_length=6, scores=[-1] * 6)


def test_retrain_emits_training_run_to_sink(tmp_path):
    sink = RecordingSink()
    retrainer = SelfLearningRetrainer(
        model=FakeModel(acc=0.6),
        retriever=FakeRetriever(),
        tracker=_tracker_with_misclassifications(),
        log_dir=str(tmp_path / "logs"),
        model_dir=str(tmp_path / "models"),
        validation_samples=["v1", "v2"],
        sink=sink,
    )

    entry = retrainer.retrain(_critical_streak())

    assert len(sink.training_runs) == 1
    emitted = sink.training_runs[0]
    assert emitted is entry
    assert emitted["severity"] == "critical"
    assert emitted["streak_sum"] == -6
    assert emitted["streak_length"] == 6
    # Accept decision + pre/post validation accuracy carried in metrics.
    assert emitted["metrics"]["accepted"] is True
    assert emitted["metrics"]["pre_val_accuracy"] == 0.6
    assert emitted["metrics"]["post_val_accuracy"] == 0.7


def test_retrain_without_sink_is_noop(tmp_path):
    # No sink provided: retraining still completes and returns the log entry.
    retrainer = SelfLearningRetrainer(
        model=FakeModel(acc=0.6),
        retriever=FakeRetriever(),
        tracker=_tracker_with_misclassifications(),
        log_dir=str(tmp_path / "logs"),
        model_dir=str(tmp_path / "models"),
        validation_samples=["v1", "v2"],
    )
    entry = retrainer.retrain(_critical_streak())
    assert entry["severity"] == "critical"


def test_retrain_emits_through_supabase_sink_row(tmp_path):
    # End-to-end through SupabasePersistence with a mock client: a training_runs
    # row is written carrying accepted + pre/post accuracy.
    from tests.test_supabase_sink import FakeClient

    client = FakeClient()
    sink = SupabasePersistence(client=client)
    retrainer = SelfLearningRetrainer(
        model=FakeModel(acc=0.6),
        retriever=FakeRetriever(),
        tracker=_tracker_with_misclassifications(),
        log_dir=str(tmp_path / "logs"),
        model_dir=str(tmp_path / "models"),
        validation_samples=["v1", "v2"],
        sink=sink,
    )
    retrainer.retrain(_critical_streak())

    assert len(client.inserted) == 1
    table, row = client.inserted[0]
    assert table == "training_runs"
    assert row["accepted"] is True
    assert row["pre_val_accuracy"] == 0.6
    assert row["post_val_accuracy"] == 0.7
