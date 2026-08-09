"""Tests for Branch A geometric grounding (grounding/geometry.py).

Covers:
- Property 1: Grounding determinism + oracle-exactness (Requirements 2.4, 2.5)
- Property 2: Handedness symmetry (Requirement 2.6)
- Unit tests for known left/right/front/behind cases (Requirements 2.2, 2.3, 2.7)
"""

import math
import os
import sys

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.processor import ScenePose
from grounding.exceptions import UngroundableSample
from grounding.geometry import geometry_features, oracle_answer

PBT_SETTINGS = settings(max_examples=200, deadline=None)

_coord = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
_vec = st.tuples(_coord, _coord, _coord)


def _valid_pose(observer, facing, target):
    """Return a ScenePose (up = world +y) or raise assume-failure if invalid."""
    pose = ScenePose(observer_pos=observer, facing_dir=facing, up_dir=(0.0, 1.0, 0.0),
                     target_pos=target)
    try:
        geometry_features(pose)
    except UngroundableSample:
        assume(False)
    return pose


# ---------------------------------------------------------------------------
# Property 1 — determinism + oracle-exactness (Requirements 2.4, 2.5)
# ---------------------------------------------------------------------------
class TestProperty1DeterminismAndOracleExactness:
    @given(observer=_vec, facing=_vec, target=_vec)
    @PBT_SETTINGS
    def test_repeated_calls_are_bit_identical(self, observer, facing, target):
        pose = _valid_pose(observer, facing, target)
        f1 = geometry_features(pose)
        f2 = geometry_features(pose)
        assert np.array_equal(f1, f2)
        assert oracle_answer(pose) == oracle_answer(pose)

    @given(observer=_vec, facing=_vec, target=_vec)
    @PBT_SETTINGS
    def test_oracle_equals_sign_of_lateral(self, observer, facing, target):
        pose = _valid_pose(observer, facing, target)
        feats = geometry_features(pose)
        lateral, sign = feats[0], feats[4]
        expected = "left" if lateral < 0 else "right"
        assert oracle_answer(pose) == expected
        assert sign == (-1.0 if lateral < 0 else 1.0)


# ---------------------------------------------------------------------------
# Property 2 — handedness symmetry (Requirement 2.6)
# ---------------------------------------------------------------------------
class TestProperty2HandednessSymmetry:
    @given(observer=_vec, facing=_vec, target=_vec)
    @PBT_SETTINGS
    def test_reflection_across_forward_axis_flips_answer(self, observer, facing, target):
        pose = _valid_pose(observer, facing, target)
        answer = oracle_answer(pose)

        # Build the unit right axis exactly as the module does, then reflect the
        # observer->target vector across the forward-up plane (negates lateral).
        o = np.asarray(observer, float)
        f = np.asarray(facing, float)
        u = np.array([0.0, 1.0, 0.0])
        f /= np.linalg.norm(f)
        r = np.cross(u, f)
        r /= np.linalg.norm(r)
        d = np.asarray(target, float) - o
        d_ref = d - 2.0 * np.dot(d, r) * r
        reflected = ScenePose(observer_pos=observer, facing_dir=facing,
                              up_dir=(0.0, 1.0, 0.0), target_pos=tuple(o + d_ref))

        flipped = oracle_answer(reflected)
        assert {answer, flipped} == {"left", "right"}


# ---------------------------------------------------------------------------
# Unit tests — known cases (Requirements 2.2, 2.3, 2.7)
# ---------------------------------------------------------------------------
class TestKnownGeometryCases:
    def test_target_to_the_right(self):
        # facing +z, target on +x side -> proven convention says "right"
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 2))
        assert oracle_answer(pose) == "right"

    def test_target_to_the_left(self):
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (-1, 0, 2))
        assert oracle_answer(pose) == "left"

    def test_target_directly_in_front_is_rejected(self):
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 5))
        with pytest.raises(UngroundableSample):
            oracle_answer(pose)

    def test_target_directly_behind_is_rejected(self):
        # Behind is still on the forward axis: lateral == 0 -> undefined -> reject
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, -5))
        with pytest.raises(UngroundableSample):
            oracle_answer(pose)

    def test_non_finite_rejected(self):
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (float("nan"), 0, 2))
        with pytest.raises(UngroundableSample):
            geometry_features(pose)

    def test_zero_facing_rejected(self):
        pose = ScenePose((0, 0, 0), (0, 0, 0), (0, 1, 0), (1, 0, 2))
        with pytest.raises(UngroundableSample):
            geometry_features(pose)

    def test_collinear_facing_up_rejected(self):
        # facing parallel to up -> right axis undefined
        pose = ScenePose((0, 0, 0), (0, 1, 0), (0, 1, 0), (1, 0, 2))
        with pytest.raises(UngroundableSample):
            geometry_features(pose)

    def test_feature_vector_dimensionality(self):
        pose = ScenePose((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 2))
        feats = geometry_features(pose)
        assert feats.shape == (5,)
