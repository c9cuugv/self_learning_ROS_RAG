"""Branch A geometric grounding: deterministic oracle + feature computation.

The left/right answer is a deterministic function of scene geometry. Given the
observer position, the direction the observer faces, the world up axis, and the
target position, we build an observer-relative frame and read the sign of the
target's lateral component.

Handedness convention
----------------------
Requirement 2.2 fixes the oracle rule as ``lateral < 0 -> "left"`` and
``lateral > 0 -> "right"``. The data-availability spike (see grounding_report.md)
empirically proved, at 97.9% agreement on 1,193 unambiguous SIMS-VSI samples,
that with the 2D cross product

    cross = f.x * d.z - f.z * d.x      (f = facing, d = observer->target)

the ground truth is ``cross < 0 -> "right"``.

To make Requirement 2.2's rule agree with that proven ground truth we define the
observer's right axis as ``right = cross(up, forward)`` (rather than
``cross(forward, up)``). With ``up = (0, 1, 0)`` this yields

    lateral = dot(d, right) = f.z * d.x - f.x * d.z = -cross

so ``cross < 0 -> "right"`` becomes ``lateral > 0 -> "right"`` exactly as the
requirement states. This single global handedness choice reproduces the 97.9%
oracle agreement.
"""

import math

import numpy as np

from data.processor import ScenePose
from grounding.exceptions import UngroundableSample

# Tolerances (Requirements 2.3 and 2.7).
_EPS = 1e-6

# Feature vector layout produced by ``geometry_features``.
FEATURE_NAMES = ("lateral", "forward", "vertical", "bearing", "sign_lateral")
FEATURE_DIM = len(FEATURE_NAMES)


def _as_vec(value, name: str, sample_id: str) -> np.ndarray:
    vec = np.asarray(value, dtype=float).ravel()
    if vec.shape != (3,):
        raise UngroundableSample(sample_id, f"{name} must be a 3-vector, got shape {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise UngroundableSample(sample_id, f"{name} contains a non-finite value")
    return vec


def _observer_frame(pose: ScenePose, sample_id: str = "<pose>"):
    """Validate a pose and return ``(lateral, forward, vertical, bearing)``.

    Raises ``UngroundableSample`` when the pose is invalid (non-finite values,
    zero-norm facing/up, collinear facing-up, or target on the forward axis
    where left/right is undefined).
    """
    observer = _as_vec(pose.observer_pos, "observer_pos", sample_id)
    facing = _as_vec(pose.facing_dir, "facing_dir", sample_id)
    up = _as_vec(pose.up_dir, "up_dir", sample_id)
    target = _as_vec(pose.target_pos, "target_pos", sample_id)

    f_norm = np.linalg.norm(facing)
    if f_norm <= _EPS:
        raise UngroundableSample(sample_id, "facing direction has near-zero norm")
    u_norm = np.linalg.norm(up)
    if u_norm <= _EPS:
        raise UngroundableSample(sample_id, "up direction has near-zero norm")

    f = facing / f_norm
    u = up / u_norm

    # right = cross(up, forward) — see module docstring for the handedness rationale.
    right = np.cross(u, f)
    r_norm = np.linalg.norm(right)
    if r_norm <= _EPS:
        raise UngroundableSample(sample_id, "facing and up directions are collinear")
    r = right / r_norm

    d = target - observer
    lateral = float(np.dot(d, r))
    forward = float(np.dot(d, f))
    vertical = float(np.dot(d, u))
    bearing = float(math.atan2(lateral, forward))

    if abs(lateral) <= _EPS:
        raise UngroundableSample(
            sample_id, "target lies on the observer's forward axis (left/right undefined)"
        )

    return lateral, forward, vertical, bearing


def geometry_features(pose: ScenePose, sample_id: str = "<pose>") -> np.ndarray:
    """Compute the Branch A geometry feature vector for a pose.

    Returns ``[lateral, forward, vertical, bearing, sign(lateral)]``. Raises
    ``UngroundableSample`` for invalid or near-forward-axis poses.
    """
    lateral, forward, vertical, bearing = _observer_frame(pose, sample_id)
    sign = -1.0 if lateral < 0 else 1.0
    return np.array([lateral, forward, vertical, bearing, sign], dtype=float)


def oracle_answer(pose: ScenePose, sample_id: str = "<pose>") -> str:
    """Return the deterministic oracle answer ``"left"`` or ``"right"``.

    ``lateral < 0 -> "left"``, ``lateral > 0 -> "right"`` (Requirement 2.2).
    Raises ``UngroundableSample`` for invalid / undefined poses.
    """
    lateral, _, _, _ = _observer_frame(pose, sample_id)
    return "left" if lateral < 0 else "right"
