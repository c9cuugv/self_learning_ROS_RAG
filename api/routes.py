"""
FastAPI Routes for the Spatial Reasoning API.

Endpoints for predictions, performance tracking, and training runs,
all backed by Supabase PostgreSQL.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Optional
from api import supabase_client as db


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


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "spatial-reasoning-api"}


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

@router.post("/predictions")
def create_prediction(body: PredictionCreate):
    """Log a new prediction to Supabase."""
    try:
        result = db.insert_prediction(body.model_dump())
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
        data = db.get_predictions(limit=limit, offset=offset)
        return {"data": data, "count": len(data)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predictions/stats")
def prediction_stats():
    """Get aggregate prediction statistics."""
    try:
        stats = db.get_prediction_stats()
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
        result = db.insert_snapshot(body.model_dump())
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/performance")
def get_latest_performance():
    """Get the latest performance snapshot."""
    try:
        data = db.get_latest_snapshot()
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
        result = db.insert_training_run(body.model_dump())
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/training-runs")
def list_training_runs(
    limit: int = Query(default=50, ge=1, le=250),
):
    """List training runs (most recent first)."""
    try:
        data = db.get_training_runs(limit=limit)
        return {"data": data, "count": len(data)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
