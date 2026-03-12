"""
Supabase Client Wrapper.

Provides typed helper methods for inserting and querying
predictions, performance snapshots, and training runs.
"""

from supabase import create_client, Client
from api.config import SUPABASE_URL, SUPABASE_ANON_KEY


def get_client() -> Client:
    """Create and return a Supabase client."""
    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

def insert_prediction(data: dict) -> dict:
    """
    Insert a prediction record.

    Expected keys: question, predicted, actual, confidence (optional)
    Auto-computes: correct, score
    """
    client = get_client()
    correct = data["predicted"] == data["actual"]
    row = {
        "question": data["question"],
        "predicted": data["predicted"],
        "actual": data["actual"],
        "correct": correct,
        "score": 1 if correct else -1,
        "confidence": data.get("confidence", 0.0),
    }
    result = client.table("predictions").insert(row).execute()
    return result.data[0] if result.data else {}


def get_predictions(limit: int = 50, offset: int = 0) -> list[dict]:
    """Get predictions, most recent first."""
    client = get_client()
    result = (
        client.table("predictions")
        .select("*")
        .order("created_at", desc=True)
        .range(offset, offset + limit - 1)
        .execute()
    )
    return result.data


def get_prediction_stats() -> dict:
    """Get aggregate prediction statistics."""
    client = get_client()
    all_rows = client.table("predictions").select("correct,score").execute()
    rows = all_rows.data
    if not rows:
        return {"total": 0, "correct": 0, "accuracy": 0.0, "cumulative_score": 0}

    total = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    cumulative_score = sum(r["score"] for r in rows)
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "cumulative_score": cumulative_score,
    }


# ---------------------------------------------------------------------------
# Performance Snapshots
# ---------------------------------------------------------------------------

def insert_snapshot(data: dict) -> dict:
    """Insert a performance snapshot."""
    client = get_client()
    result = client.table("performance_snapshots").insert(data).execute()
    return result.data[0] if result.data else {}


def get_latest_snapshot() -> dict | None:
    """Get the most recent performance snapshot."""
    client = get_client()
    result = (
        client.table("performance_snapshots")
        .select("*")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    return result.data[0] if result.data else None


# ---------------------------------------------------------------------------
# Training Runs
# ---------------------------------------------------------------------------

def insert_training_run(data: dict) -> dict:
    """Insert a training run log."""
    client = get_client()
    result = client.table("training_runs").insert(data).execute()
    return result.data[0] if result.data else {}


def get_training_runs(limit: int = 50) -> list[dict]:
    """Get training runs, most recent first."""
    client = get_client()
    result = (
        client.table("training_runs")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return result.data
