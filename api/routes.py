"""
FastAPI Routes for the Spatial Reasoning API.

Endpoints for predictions, performance tracking, and training runs,
all backed by Supabase PostgreSQL.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Optional
from api import inference as inference_module
from grounding.exceptions import UngroundableSample


def _db():
    """Lazily import the Supabase client wrapper.

    Deferred so the API package stays importable in environments where the
    ``supabase`` package (or its credentials) is unavailable — e.g. the offline
    inference-endpoint test environment. The prediction/snapshot/training-run
    handlers below only need it at call time.
    """
    from api import supabase_client as db

    return db


router = APIRouter(prefix="/api", tags=["api"])


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class PredictionCreate(BaseModel):
    """Request body for creating a prediction."""
    question: str
    predicted: str = Field(..., pattern="^(left|right)$")
    actual: str = Field(..., pattern="^(left|right)$")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class SnapshotCreate(BaseModel):
    """Request body for saving a performance snapshot."""
    total_predictions: int
    correct_predictions: int
    accuracy: float
    cumulative_score: int
    moving_avg_accuracy: float
    worst_streak_sum: Optional[int] = None
    worst_streak_severity: Optional[str] = None
    needs_retraining: bool = False


class TrainingRunCreate(BaseModel):
    """Request body for logging a training run."""
    severity: str
    streak_sum: int
    streak_length: int
    misclassified_count: int
    finetune_samples: int
    learning_rate: float
    metrics: dict = Field(default_factory=dict)


Vec3 = tuple[float, float, float]


class PredictRequest(BaseModel):
    """Request body for the authenticated inference endpoint.

    Supports two Branch A grounding shapes:

    (a) explicit pose: ``observer_pos``, ``facing_dir`` (or ``facing_pos``),
        optional ``up_dir`` (default ``(0, 1, 0)``), and ``target_pos``;
    (b) scene reference: ``scene_id`` + ``traj`` + object-type names, resolved
        to positions via the instance linker (strict tier).
    """
    question: str = ""
    # (a) explicit pose
    observer_pos: Optional[Vec3] = None
    facing_dir: Optional[Vec3] = None
    facing_pos: Optional[Vec3] = None
    up_dir: Optional[Vec3] = None
    target_pos: Optional[Vec3] = None
    # (b) scene reference
    scene_id: Optional[str] = None
    traj: Optional[str] = None
    observer_object: Optional[str] = None
    facing_object: Optional[str] = None
    target_object: Optional[str] = None


class PredictResponse(BaseModel):
    """Inference response: a grounded left/right prediction."""
    predicted: str = Field(..., pattern="^(left|right)$")
    confidence: float = Field(..., ge=0.0, le=1.0)
    branch: str


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "spatial-reasoning-api"}


# ---------------------------------------------------------------------------
# Inference (authenticated — sits behind the X-API-Key middleware)
# ---------------------------------------------------------------------------

@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    """Run a grounded left/right prediction for an authenticated request.

    Authentication is enforced by the ``X-API-Key`` middleware in
    ``api/__init__.py`` (``/api/predict`` is intentionally NOT in the public
    allowlist), so a missing/invalid key is rejected with 401 before this
    handler runs (R8.4).

    Returns ``{predicted, confidence, branch}`` for a groundable request
    (R8.3). An ungroundable request is refused with HTTP 422 and no predicted
    answer (R7.4); such a request is never added to any training/fine-tune data
    (R7.5) — this handler performs no training side effect.
    """
    service = inference_module.get_inference_service()
    if service is None:
        # Model was never loaded (misconfiguration) — do not fabricate a result.
        raise HTTPException(
            status_code=503,
            detail="Inference service unavailable: grounded model not loaded.",
        )
    try:
        return service.predict(body)
    except UngroundableSample as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "ungroundable",
                "message": "Sample cannot be grounded; prediction refused.",
                "reason": exc.reason,
            },
        )


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

@router.post("/predictions")
def create_prediction(body: PredictionCreate):
    """Log a new prediction to Supabase."""
    try:
        result = _db().insert_prediction(body.model_dump())
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predictions")
def list_predictions(
    limit: int = Query(default=50, ge=1, le=250),
    offset: int = Query(default=0, ge=0),
):
    """List predictions (most recent first)."""
    try:
        data = _db().get_predictions(limit=limit, offset=offset)
        return {"data": data, "count": len(data)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predictions/stats")
def prediction_stats():
    """Get aggregate prediction statistics."""
    try:
        stats = _db().get_prediction_stats()
        return {"data": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Performance Snapshots
# ---------------------------------------------------------------------------

@router.post("/performance")
def create_snapshot(body: SnapshotCreate):
    """Save a performance snapshot."""
    try:
        result = _db().insert_snapshot(body.model_dump())
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/performance")
def get_latest_performance():
    """Get the latest performance snapshot."""
    try:
        data = _db().get_latest_snapshot()
        if data is None:
            return {"data": None, "message": "No snapshots yet"}
        return {"data": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Training Runs
# ---------------------------------------------------------------------------

@router.post("/training-runs")
def create_training_run(body: TrainingRunCreate):
    """Log a retraining event."""
    try:
        result = _db().insert_training_run(body.model_dump())
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/training-runs")
def list_training_runs(
    limit: int = Query(default=50, ge=1, le=250),
):
    """List training runs (most recent first)."""
    try:
        data = _db().get_training_runs(limit=limit)
        return {"data": data, "count": len(data)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
