"""
Tests for SupabasePersistence (self_learning/supabase_sink.py).

Task 10.3. Validates: Requirements 10.1, 10.2, 10.3, 10.4, 10.5.

These tests use a mock client and run fully offline — no ``supabase`` package,
no network, no database. The sink accepts an injected client (dependency
injection), which is exactly what makes this possible.
"""

import time
from types import SimpleNamespace

import pytest

from self_learning.supabase_sink import SupabasePersistence
from self_learning.performance_tracker import (
    PerformanceTracker,
    PredictionRecord,
    PerformanceSnapshot,
)
from self_learning.kadanes import StreakResult


class FakeClient:
    """
    Minimal stand-in for a supabase-py client supporting the
    ``client.table(name).insert(row).execute()`` chain.

    ``fail_times`` makes the first N execute() calls raise, to exercise retry.
    """

    def __init__(self, fail_times: int = 0):
        self.inserted: list[tuple[str, dict]] = []
        self.fail_times = fail_times
        self.attempts = 0
        self._table = None
        self._row = None

    def table(self, name: str):
        self._table = name
        return self

    def insert(self, row: dict):
        self._row = row
        return self

    def execute(self):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise RuntimeError("transient supabase failure")
        self.inserted.append((self._table, dict(self._row)))
        return SimpleNamespace(data=[self._row])


def _prediction_record(correct: bool = False) -> PredictionRecord:
    return PredictionRecord(
        timestamp=time.time(),
        question="If I face the sofa, is the lamp left or right?",
        predicted="left",
        actual="left" if correct else "right",
        correct=correct,
        score=1 if correct else -1,
        confidence=0.83,
    )


def _snapshot() -> PerformanceSnapshot:
    streak = StreakResult(worst_sum=-6, start_idx=2, end_idx=7,
                          streak_length=6, scores=[-1] * 6)
    return PerformanceSnapshot(
        timestamp=time.time(),
        total_predictions=100,
        correct_predictions=61,
        accuracy=0.61,
        cumulative_score=22,
        moving_avg_accuracy=0.6,
        worst_streak=streak,
        needs_retraining=True,
    )


def _training_log() -> dict:
    return {
        "timestamp": "2024-01-01T00:00:00",
        "severity": "critical",
        "streak_sum": -6,
        "streak_length": 6,
        "misclassified_count": 6,
        "finetune_samples": 24,
        "learning_rate": 0.001,
        "metrics": {
            "accepted": True,
            "pre_val_accuracy": 0.61,
            "post_val_accuracy": 0.67,
        },
    }


class TestPredictionRow:
    def test_prediction_row_shape(self):
        client = FakeClient()
        sink = SupabasePersistence(client=client)
        ok = sink.on_prediction(_prediction_record(), branch="A_geometry",
                                scene_id="scene_42")
        assert ok is True
        assert len(client.inserted) == 1
        table, row = client.inserted[0]
        assert table == "predictions"
        assert row["branch"] == "A_geometry"
        assert row["scene_id"] == "scene_42"
        for key in ("question", "predicted", "actual", "correct", "score",
                    "confidence"):
            assert key in row

    def test_missing_branch_rejected_and_retained_locally(self):
        client = FakeClient()
        sink = SupabasePersistence(client=client)
        ok = sink.on_prediction(_prediction_record(), branch=None,
                                scene_id="scene_1")
        assert ok is False
        assert client.inserted == []
        assert len(sink.local_fallback) == 1
        assert sink.local_fallback[0]["type"] == "prediction"

    def test_missing_scene_id_rejected(self):
        client = FakeClient()
        sink = SupabasePersistence(client=client)
        ok = sink.on_prediction(_prediction_record(), branch="B_vision",
                                scene_id="")
        assert ok is False
        assert client.inserted == []
        assert len(sink.local_fallback) == 1


class TestSnapshotRow:
    def test_snapshot_row_shape_includes_worst_streak(self):
        client = FakeClient()
        sink = SupabasePersistence(client=client)
        ok = sink.on_snapshot(_snapshot())
        assert ok is True
        table, row = client.inserted[0]
        assert table == "performance_snapshots"
        assert row["worst_streak_sum"] == -6
        assert row["worst_streak_severity"] == "critical"
        assert row["needs_retraining"] is True
        assert row["total_predictions"] == 100


class TestTrainingRunRow:
    def test_training_run_row_shape(self):
        client = FakeClient()
        sink = SupabasePersistence(client=client)
        ok = sink.on_training_run(_training_log())
        assert ok is True
        table, row = client.inserted[0]
        assert table == "training_runs"
        assert row["accepted"] is True
        assert row["pre_val_accuracy"] == 0.61
        assert row["post_val_accuracy"] == 0.67
        assert row["severity"] == "critical"


class TestRetryAndFallback:
    def test_retry_then_success(self):
        # Fail twice, succeed on the third attempt.
        client = FakeClient(fail_times=2)
        sink = SupabasePersistence(client=client, max_retries=3)
        ok = sink.on_snapshot(_snapshot())
        assert ok is True
        assert client.attempts == 3
        assert len(client.inserted) == 1
        assert sink.local_fallback == []

    def test_permanent_failure_falls_back_without_raising(self):
        # Always fails: 1 initial + 3 retries = 4 attempts, then local fallback.
        client = FakeClient(fail_times=99)
        sink = SupabasePersistence(client=client, max_retries=3)
        ok = sink.on_training_run(_training_log())  # must NOT raise
        assert ok is False
        assert client.attempts == 4
        assert len(sink.local_fallback) == 1
        assert sink.local_fallback[0]["type"] == "training_run"


class TestDefaultClientIsLazy:
    def test_no_supabase_import_until_used(self):
        # Constructing with an injected client must never touch the default
        # factory, so no supabase package is required.
        sink = SupabasePersistence(client=FakeClient())
        assert sink.on_prediction(_prediction_record(), "A_geometry", "s1")


class TestTrackerWiring:
    def test_tracker_emits_prediction_to_sink(self):
        client = FakeClient()
        sink = SupabasePersistence(client=client)
        tracker = PerformanceTracker(window_size=50, adaptive_threshold=False,
                                     sink=sink)
        tracker.record_prediction("q", "left", "left",
                                  branch="A_geometry", scene_id="scene_9")
        assert len(client.inserted) == 1
        assert client.inserted[0][0] == "predictions"
        assert client.inserted[0][1]["scene_id"] == "scene_9"

    def test_tracker_without_sink_is_unchanged(self):
        tracker = PerformanceTracker(window_size=50, adaptive_threshold=False)
        rec = tracker.record_prediction("q", "left", "left")
        assert rec.correct is True  # no sink, no error, normal behaviour

    def test_get_snapshot_emits_but_summary_does_not(self):
        client = FakeClient()
        sink = SupabasePersistence(client=client)
        tracker = PerformanceTracker(window_size=50, adaptive_threshold=False,
                                     sink=sink)
        for _ in range(5):
            tracker.record_prediction("q", "left", "left",
                                      branch="A_geometry", scene_id="s")
        pred_writes = len(client.inserted)
        tracker.summary()  # must NOT emit a snapshot
        assert len(client.inserted) == pred_writes
        tracker.get_snapshot()  # SHOULD emit a snapshot
        assert len(client.inserted) == pred_writes + 1
        assert client.inserted[-1][0] == "performance_snapshots"
