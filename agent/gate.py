"""Phase 1 -> Phase 2 grounding gate (Requirement 14).

Phase 2 (the Prime Agent agentic layer) may only start once the Phase-1 grounded
model has been *directly measured* to beat random on a labelled held-out subset
of at least 200 samples (R14.1, R14.2), and is blocked entirely when the grounding
decision is Branch C (R14.3).

Crucially the gate does NOT trust a pre-computed demonstration flag. It calls a
``measure_fn`` that actually measures held-out accuracy. The default measurement
(:func:`default_held_out_measurement`) rebuilds real Branch A samples via
``grounding.data_builder`` and evaluates a freshly trained ``GroundedSpatialModel``
(``models.grounded_model``). Tests inject a stub ``measure_fn`` to exercise the
gate logic offline without the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

# Gate constants (mirrors Requirement 14.1/14.2 and models.grounded_model).
MIN_HELD_OUT_ACCURACY = 0.60      # measured accuracy must be strictly greater
MIN_HELD_OUT_SAMPLES = 200        # labelled held-out subset size floor
BRANCH_C = "C_ungrounded"

# A measurement returns (measured_accuracy, held_out_sample_count).
MeasureFn = Callable[[], Tuple[float, int]]


class PhaseGateError(RuntimeError):
    """Raised when a Phase 2 entrypoint is invoked while the gate is not passed."""


@dataclass(frozen=True)
class GateResult:
    """Outcome of a direct Phase 2 gate verification.

    Attributes:
        passed: Whether Phase 2 Prime Agent integration is authorized.
        accuracy: The measured held-out accuracy (0.0 when not measured, e.g. Branch C).
        n: The number of labelled held-out samples the accuracy was measured on.
        branch: The active grounding decision branch.
        reason: Human-readable explanation of the decision.
    """

    passed: bool
    accuracy: float
    n: int
    branch: str
    reason: str

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "accuracy": self.accuracy,
            "n": self.n,
            "branch": self.branch,
            "reason": self.reason,
        }


def verify_phase2_gate(
    branch: str,
    measure_fn: Optional[MeasureFn] = None,
    *,
    min_accuracy: float = MIN_HELD_OUT_ACCURACY,
    min_samples: int = MIN_HELD_OUT_SAMPLES,
) -> GateResult:
    """Verify whether Phase 2 may begin by MEASURING held-out accuracy directly.

    Args:
        branch: The recorded grounding decision (``A_geometry`` / ``B_vision`` /
            ``C_ungrounded``).
        measure_fn: Callable returning ``(accuracy, n)`` measured on a labelled
            held-out subset. Defaults to :func:`default_held_out_measurement`,
            which trains and evaluates the real grounded model. Injected in tests.
        min_accuracy: Accuracy must be strictly greater than this (default 0.60).
        min_samples: Minimum labelled held-out subset size (default 200).

    Returns:
        A :class:`GateResult`. ``passed`` is True only when the branch is
        groundable AND the measured accuracy strictly exceeds ``min_accuracy``
        over at least ``min_samples`` held-out samples.
    """
    # R14.3 — Branch C blocks Phase 2 entirely; record it as a documented outcome.
    if branch == BRANCH_C:
        return GateResult(
            passed=False,
            accuracy=0.0,
            n=0,
            branch=branch,
            reason=(
                "Grounding decision is Branch C (ungroundable). Phase 2 Prime Agent "
                "integration is blocked; recorded as a documented Branch C outcome."
            ),
        )

    # R14.2 — measure directly, never trust a precomputed flag.
    fn = measure_fn or default_held_out_measurement
    accuracy, n = fn()

    if n < min_samples:
        return GateResult(
            passed=False,
            accuracy=float(accuracy),
            n=int(n),
            branch=branch,
            reason=(
                f"Held-out subset too small: measured on {n} samples, "
                f"require at least {min_samples}."
            ),
        )

    if accuracy > min_accuracy:
        return GateResult(
            passed=True,
            accuracy=float(accuracy),
            n=int(n),
            branch=branch,
            reason=(
                f"Measured held-out accuracy {accuracy:.4f} > {min_accuracy} on "
                f"{n} samples. Phase 2 authorized."
            ),
        )

    return GateResult(
        passed=False,
        accuracy=float(accuracy),
        n=int(n),
        branch=branch,
        reason=(
            f"Measured held-out accuracy {accuracy:.4f} <= {min_accuracy} on {n} "
            f"samples. Phase 2 blocked (grounded model does not beat random)."
        ),
    )


def require_phase2_authorized(
    branch: str,
    measure_fn: Optional[MeasureFn] = None,
    *,
    min_accuracy: float = MIN_HELD_OUT_ACCURACY,
    min_samples: int = MIN_HELD_OUT_SAMPLES,
) -> GateResult:
    """Return the gate result, or raise :class:`PhaseGateError` if not authorized.

    Phase 2 entrypoints call this to refuse to start when the gate fails or when
    the grounding decision is Branch C (R14.1, R14.3).
    """
    result = verify_phase2_gate(
        branch, measure_fn, min_accuracy=min_accuracy, min_samples=min_samples
    )
    if not result.passed:
        raise PhaseGateError(result.reason)
    return result


def default_held_out_measurement(
    *,
    min_samples: int = MIN_HELD_OUT_SAMPLES,
    tier: str = "strict",
    random_state: int = 42,
) -> Tuple[float, int]:
    """Directly measure held-out accuracy of the grounded model on real data.

    Rebuilds Branch A samples (``grounding.data_builder``), splits off a labelled
    held-out subset of at least ``min_samples``, trains a ``GroundedSpatialModel``
    on the remainder, and returns ``(held_out_accuracy, held_out_n)``.

    Heavy imports are deferred to call time so importing :mod:`agent.gate` (and
    thus the whole Phase 2 layer) stays cheap and offline-friendly. This function
    is only invoked when no ``measure_fn`` is supplied.
    """
    import random

    from grounding.data_builder import build_branch_a_samples_linked
    from grounding.feature_extractor import GroundedFeatureExtractor
    from models.grounded_model import GroundedSpatialModel

    samples = build_branch_a_samples_linked(tier=tier)
    if len(samples) < min_samples * 2:
        # Not enough data to carve a >=min_samples held-out subset and still train.
        held_out_n = min(len(samples), min_samples)
        return 0.0, held_out_n

    rng = random.Random(random_state)
    shuffled = samples[:]
    rng.shuffle(shuffled)

    held_out_n = max(min_samples, len(shuffled) // 5)  # ~20%, floor at min_samples
    test = shuffled[:held_out_n]
    train = shuffled[held_out_n:]

    extractor = GroundedFeatureExtractor(branch="A_geometry")
    model = GroundedSpatialModel(extractor, classifier_type="logistic",
                                 random_state=random_state)
    model.train(train)
    accuracy = model.held_out_accuracy(test)
    return float(accuracy), int(held_out_n)
