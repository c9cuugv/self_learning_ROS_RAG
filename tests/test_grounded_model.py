"""Tests for GroundedSpatialModel.

Covers:
- Property 3: No training on noise (Requirements 7.1, 7.3)
- Unit tests for the model contract (Requirements 6.1, 6.3, 6.4)
- Integration: real SIMS-VSI Branch A data clears the >0.60 gate (Req 6.6)
"""

import os
import sys
import tempfile

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.processor import GroundingPayload, ScenePose, SpatialSample, split_dataset
from grounding.exceptions import UngroundableSample
from grounding.feature_extractor import GroundedFeatureExtractor
from models.grounded_model import GroundedSpatialModel

PBT_SETTINGS = settings(max_examples=100, deadline=None)


def _mk_sample(sample_id, answer, available, valid_pose=True):
    if valid_pose:
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0),
                         (1 if answer == "right" else -1, 0, 2))
    else:
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 5))  # forward axis
    return SpatialSample(
        id=sample_id, question="q", answer=answer,
        observer_object="a", facing_object="b", target_object="c",
        question_type="obj_rel_direction_easy", scene_id="000000",
        grounding=GroundingPayload(branch="A_geometry", pose=pose, available=available),
    )


# ---------------------------------------------------------------------------
# Property 3 — No training on noise (Requirements 7.1, 7.3)
# ---------------------------------------------------------------------------
class TestProperty3NoTrainingOnNoise:
    @given(
        flags=st.lists(
            st.tuples(st.booleans(), st.sampled_from(["left", "right"])),
            min_size=1, max_size=40,
        )
    )
    @PBT_SETTINGS
    def test_unavailable_samples_never_enter_training_matrix(self, flags):
        samples = [
            _mk_sample(f"s{i}", answer, available)
            for i, (available, answer) in enumerate(flags)
        ]
        model = GroundedSpatialModel(GroundedFeatureExtractor("A_geometry"),
                                     classifier_type="logistic")
        X, y, kept = model.build_training_matrix(samples)

        # No sample with available == False survives into the matrix.
        assert all(s.grounding.available for s in kept)
        # Matrix row count matches the kept sample count exactly.
        assert X.shape[0] == len(kept)
        assert len(y) == len(kept)
        expected = sum(1 for a, _ in flags if a)
        assert len(kept) == expected


# ---------------------------------------------------------------------------
# Unit tests — model contract (Requirements 6.1, 6.3, 6.4)
# ---------------------------------------------------------------------------
class TestModelContract:
    def _trained_model(self):
        samples = ([_mk_sample(f"L{i}", "left", True) for i in range(15)]
                   + [_mk_sample(f"R{i}", "right", True) for i in range(15)])
        model = GroundedSpatialModel(GroundedFeatureExtractor("A_geometry"),
                                     classifier_type="logistic")
        model.train(samples)
        return model

    def test_train_predict_round_trip(self):
        model = self._trained_model()
        pred, conf = model.predict(_mk_sample("t1", "right", True))
        assert pred in ("left", "right")
        assert 0.0 <= conf <= 1.0

    def test_bare_text_rejected(self):
        model = self._trained_model()
        with pytest.raises(TypeError):
            model.predict("is the x to the left or the right?")

    def test_ungroundable_predict_raises_and_preserves_state(self):
        model = self._trained_model()
        before = model._classifier.coef_.copy()
        with pytest.raises(UngroundableSample):
            model.predict(_mk_sample("bad", "left", available=False))
        after = model._classifier.coef_
        assert np.array_equal(before, after)

    def test_invalid_pose_predict_raises(self):
        model = self._trained_model()
        with pytest.raises(UngroundableSample):
            model.predict(_mk_sample("fwd", "left", available=True, valid_pose=False))

    def test_save_load_round_trip(self):
        model = self._trained_model()
        with tempfile.TemporaryDirectory() as d:
            model.save(d)
            reloaded = GroundedSpatialModel(GroundedFeatureExtractor("A_geometry"),
                                            classifier_type="logistic")
            reloaded.load(d)
        pred, conf = reloaded.predict(_mk_sample("t2", "left", True))
        assert pred in ("left", "right")

    def test_excludes_unavailable_from_training(self):
        samples = ([_mk_sample(f"L{i}", "left", True) for i in range(10)]
                   + [_mk_sample(f"R{i}", "right", True) for i in range(10)]
                   + [_mk_sample(f"N{i}", "left", False) for i in range(5)])
        model = GroundedSpatialModel(GroundedFeatureExtractor("A_geometry"),
                                     classifier_type="logistic")
        metrics = model.train(samples)
        assert metrics["train_samples"] == 20
        assert metrics["excluded_samples"] == 5


# ---------------------------------------------------------------------------
# Integration — real SIMS-VSI Branch A data clears the >0.60 gate (Req 6.6)
# ---------------------------------------------------------------------------
class TestRealDataIntegration:
    def test_grounded_model_beats_gate_on_real_data(self):
        from grounding.data_builder import build_branch_a_samples, DEFAULT_PARQUET

        if not os.path.exists(DEFAULT_PARQUET):
            pytest.skip("SIMS-VSI parquet not available")

        samples = build_branch_a_samples()
        assert len(samples) >= 200, f"expected >=200 unambiguous samples, got {len(samples)}"

        train, val, test = split_dataset(samples, 0.8, 0.1, 0.1, seed=42)
        model = GroundedSpatialModel(GroundedFeatureExtractor("A_geometry"),
                                     classifier_type="logistic")
        model.train(train, val)
        acc = model.held_out_accuracy(test)
        assert acc > 0.60, f"held-out accuracy {acc:.4f} did not clear the 0.60 gate"
        assert model.is_successfully_grounded(test)
