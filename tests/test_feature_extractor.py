"""Unit tests for GroundedFeatureExtractor Branch A path and exclusion.

Covers Requirements 5.1, 5.2, 5.3, 5.4, 7.2, 7.3.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.processor import GroundingPayload, ScenePose, SpatialSample
from grounding.exceptions import UngroundableSample
from grounding.feature_extractor import GroundedFeatureExtractor


def _sample(sample_id="s1", pose=None, available=True, branch="A_geometry", grounding=True):
    payload = None
    if grounding:
        payload = GroundingPayload(branch=branch, pose=pose, available=available)
    return SpatialSample(
        id=sample_id, question="is the x to the left or the right of the y?",
        answer="left", observer_object="a", facing_object="b", target_object="c",
        question_type="obj_rel_direction_easy", scene_id="000000", grounding=payload,
    )


_POSE = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 2))


class TestBranchAExtraction:
    def test_geometry_only_vector_has_fixed_dim(self):
        ext = GroundedFeatureExtractor("A_geometry")  # no text encoder
        vec = ext.extract(_sample(pose=_POSE)).concat()
        assert vec.shape == (5,)  # geometry features only

    def test_same_dim_across_samples(self):
        ext = GroundedFeatureExtractor("A_geometry")
        p2 = ScenePose((1, 1, 1), (1, 0, 0), (0, 1, 0), (1, 0, 5))
        d1 = ext.extract(_sample("s1", pose=_POSE)).concat().shape
        d2 = ext.extract(_sample("s2", pose=p2)).concat().shape
        assert d1 == d2

    def test_concat_order_text_first_grounding_second(self):
        class FakeEncoder:
            def encode(self, qs):
                return [np.array([1.0, 2.0, 3.0])]

        ext = GroundedFeatureExtractor("A_geometry", text_encoder=FakeEncoder())
        fv = ext.extract(_sample(pose=_POSE))
        combined = fv.concat()
        # text (3) first, then geometry (5)
        assert combined.shape == (8,)
        assert np.array_equal(combined[:3], np.array([1.0, 2.0, 3.0]))
        assert np.array_equal(combined[3:], fv.grounding_feats)


class TestUngroundableExclusion:
    def test_branch_c_raises(self):
        ext = GroundedFeatureExtractor("C_ungrounded")
        with pytest.raises(UngroundableSample):
            ext.extract(_sample(pose=_POSE))

    def test_missing_payload_raises(self):
        ext = GroundedFeatureExtractor("A_geometry")
        with pytest.raises(UngroundableSample):
            ext.extract(_sample(grounding=False))

    def test_unavailable_payload_raises(self):
        ext = GroundedFeatureExtractor("A_geometry")
        with pytest.raises(UngroundableSample):
            ext.extract(_sample(pose=_POSE, available=False))

    def test_missing_pose_raises(self):
        ext = GroundedFeatureExtractor("A_geometry")
        with pytest.raises(UngroundableSample):
            ext.extract(_sample(pose=None))

    def test_invalid_pose_on_forward_axis_raises(self):
        ext = GroundedFeatureExtractor("A_geometry")
        bad = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 5))  # directly ahead
        with pytest.raises(UngroundableSample):
            ext.extract(_sample(pose=bad))
