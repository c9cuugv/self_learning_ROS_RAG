"""Inference service for the authenticated ``/api/predict`` endpoint.

``InferenceService`` loads the :class:`GroundedSpatialModel` exactly once at
construction and reuses the same instance across every prediction request
(Requirement 8.1). If the model cannot be loaded it raises
:class:`ModelUnavailableError` so the service fails to start rather than serving
un-backed predictions (Requirement 8.2).

Two request shapes are supported for building a Branch A grounding payload:

(a) **Explicit pose** — ``observer_pos``, ``facing_dir`` (or ``facing_pos``),
    optional ``up_dir`` (defaults to ``(0, 1, 0)``), and ``target_pos``.
(b) **Scene reference** — ``scene_id`` + ``traj`` + object-type names
    (``observer_object`` / ``facing_object`` / ``target_object``) resolved to
    world positions through an :class:`InstanceLinker` at the ``strict`` tier.

If neither shape yields a groundable pose, :class:`UngroundableSample` is
raised and the route maps it to HTTP 422 — the endpoint never guesses
(Requirements 7.4, 8.x, honesty principle).

This module deliberately avoids importing FastAPI/pydantic or the ``supabase``
package at import time. The request object is duck-typed (attributes read via
``getattr``) and the persistence sink is dependency-injected, so the service is
usable and testable without the API extras or any network access.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from data.processor import GroundingPayload, ScenePose, SpatialSample
from grounding.exceptions import UngroundableSample
from grounding.feature_extractor import GroundedFeatureExtractor
from grounding.instance_linkage import InstanceLinker
from models.grounded_model import GroundedSpatialModel

logger = logging.getLogger(__name__)

_DEFAULT_UP = (0.0, 1.0, 0.0)


class ModelUnavailableError(RuntimeError):
    """Raised when the grounded model cannot be loaded at service startup (R8.2)."""


def _as_triple(value: Any) -> Optional[tuple[float, float, float]]:
    """Coerce a 3-sequence into a float tuple, or return None when absent/invalid."""
    if value is None:
        return None
    seq = list(value)
    if len(seq) != 3:
        return None
    return (float(seq[0]), float(seq[1]), float(seq[2]))


class InferenceService:
    """Loads the grounded model once and serves left/right predictions."""

    def __init__(
        self,
        model_dir: str,
        extractor: Optional[GroundedFeatureExtractor] = None,
        sink: Optional[Any] = None,
        linker: Optional[InstanceLinker] = None,
        model: Optional[GroundedSpatialModel] = None,
    ):
        """Load and cache the model instance.

        Args:
            model_dir: Directory containing a saved ``GroundedSpatialModel``.
            extractor: Feature extractor for the active branch. Defaults to a
                Branch A geometry extractor.
            sink: Optional ``SupabasePersistence``-shaped object for best-effort
                prediction logging (injected; may be ``None``).
            linker: Optional ``InstanceLinker`` for scene-reference requests.
            model: Optional pre-built model (mainly for tests); when provided it
                is used directly instead of loading from ``model_dir``.
        """
        self.extractor = extractor or GroundedFeatureExtractor(branch="A_geometry")
        self.sink = sink
        self.linker = linker

        if model is not None:
            self.model = model
        else:
            self.model = GroundedSpatialModel(self.extractor)
            try:
                self.model.load(model_dir)
            except Exception as exc:  # noqa: BLE001 - surface as unavailable
                raise ModelUnavailableError(
                    f"Grounded model could not be loaded from {model_dir!r}: {exc}"
                ) from exc

        if not getattr(self.model, "is_trained", False):
            raise ModelUnavailableError(
                f"Grounded model loaded from {model_dir!r} is not trained; "
                "refusing to serve predictions."
            )

    # ------------------------------------------------------------------
    # request -> SpatialSample (Branch A grounding payload)
    # ------------------------------------------------------------------
    def _build_sample(self, req: Any) -> SpatialSample:
        """Build a groundable :class:`SpatialSample` from a request object.

        Raises :class:`UngroundableSample` when neither an explicit pose nor a
        resolvable scene reference is available.
        """
        question = getattr(req, "question", "") or ""
        scene_id = getattr(req, "scene_id", None)
        up_dir = _as_triple(getattr(req, "up_dir", None)) or _DEFAULT_UP

        observer_pos = _as_triple(getattr(req, "observer_pos", None))
        target_pos = _as_triple(getattr(req, "target_pos", None))
        facing_dir = _as_triple(getattr(req, "facing_dir", None))
        facing_pos = _as_triple(getattr(req, "facing_pos", None))

        pose: Optional[ScenePose] = None
        req_id = getattr(req, "id", None) or (scene_id or "<request>")

        # (a) explicit pose
        if observer_pos is not None and target_pos is not None and (
            facing_dir is not None or facing_pos is not None
        ):
            if facing_dir is None:
                facing_dir = (
                    facing_pos[0] - observer_pos[0],
                    facing_pos[1] - observer_pos[1],
                    facing_pos[2] - observer_pos[2],
                )
            pose = ScenePose(
                observer_pos=observer_pos,
                facing_dir=facing_dir,
                up_dir=up_dir,
                target_pos=target_pos,
            )
        # (b) scene reference resolved via InstanceLinker (strict tier)
        elif scene_id and self.linker is not None:
            traj = getattr(req, "traj", None)
            obs_name = getattr(req, "observer_object", None)
            face_name = getattr(req, "facing_object", None)
            tgt_name = getattr(req, "target_object", None)
            if traj is None or not (obs_name and face_name and tgt_name):
                raise UngroundableSample(
                    req_id,
                    "scene-reference request missing traj or object-type names",
                )
            obs_p = self.linker.resolve_pos(scene_id, str(traj), obs_name, tier="strict")
            face_p = self.linker.resolve_pos(scene_id, str(traj), face_name, tier="strict")
            tgt_p = self.linker.resolve_pos(scene_id, str(traj), tgt_name, tier="strict")
            if obs_p is None or face_p is None or tgt_p is None:
                raise UngroundableSample(
                    req_id,
                    "could not resolve observer/facing/target instances for scene",
                )
            facing_dir = (
                face_p[0] - obs_p[0],
                face_p[1] - obs_p[1],
                face_p[2] - obs_p[2],
            )
            pose = ScenePose(
                observer_pos=obs_p,
                facing_dir=facing_dir,
                up_dir=up_dir,
                target_pos=tgt_p,
            )
        else:
            raise UngroundableSample(
                req_id,
                "request has neither an explicit pose nor a resolvable scene/objects",
            )

        return SpatialSample(
            id=str(req_id),
            question=question,
            answer="",  # unknown at inference time (R8.4)
            observer_object=getattr(req, "observer_object", "") or "",
            facing_object=getattr(req, "facing_object", "") or "",
            target_object=getattr(req, "target_object", "") or "",
            question_type="inference",
            video_path=getattr(req, "video_path", "") or "",
            scene_id=scene_id or "inference",
            grounding=GroundingPayload(branch="A_geometry", pose=pose, available=True),
        )

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------
    def predict(self, req: Any) -> dict:
        """Run inference for ``req`` and return ``{predicted, confidence, branch}``.

        The grounded sample is built first; an ungroundable request propagates
        :class:`UngroundableSample` (mapped to HTTP 422 by the route) BEFORE any
        model call, so no refused request is ever answered or logged as a
        prediction (Requirements 7.4, 7.5).
        """
        sample = self._build_sample(req)
        predicted, confidence = self.model.predict(sample)
        branch = sample.grounding.branch

        result = {
            "predicted": predicted,
            "confidence": float(confidence),
            "branch": branch,
        }

        # Best-effort Supabase logging; a logging failure must not fail the
        # request (Requirements 8.5, 8.6). ``actual`` is absent at inference.
        self._log_prediction(sample, result)
        return result

    def _log_prediction(self, sample: SpatialSample, result: dict) -> None:
        if self.sink is None:
            return
        record = {
            "question": sample.question,
            "predicted": result["predicted"],
            "actual": None,  # unknown at inference time (R8.4/8.5)
            "confidence": result["confidence"],
        }
        try:
            self.sink.on_prediction(record, result["branch"], sample.scene_id)
        except Exception as exc:  # noqa: BLE001 - logging must never fail the request
            logger.error(
                "Supabase prediction logging failed (returning prediction anyway): %s",
                exc,
            )


# ---------------------------------------------------------------------------
# module-level service holder (configured at app startup / in tests)
# ---------------------------------------------------------------------------
_service: Optional[InferenceService] = None


def set_inference_service(service: Optional[InferenceService]) -> None:
    """Install (or clear) the process-wide inference service instance."""
    global _service
    _service = service


def get_inference_service() -> Optional[InferenceService]:
    """Return the configured inference service, or ``None`` if unconfigured."""
    return _service


def configure_inference_service(
    model_dir: str,
    extractor: Optional[GroundedFeatureExtractor] = None,
    sink: Optional[Any] = None,
    linker: Optional[InstanceLinker] = None,
) -> InferenceService:
    """Build the service (loading the model once) and install it as the singleton.

    Propagates :class:`ModelUnavailableError` so a misconfigured/absent model
    causes startup to fail rather than serving (R8.2).
    """
    service = InferenceService(
        model_dir, extractor=extractor, sink=sink, linker=linker
    )
    set_inference_service(service)
    return service
