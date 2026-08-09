"""
Supabase persistence sink for the self-learning loop.

``SupabasePersistence`` bridges Performance_Tracker / Retrainer events to the
Supabase tables defined in ``supabase/migrations/0001_init.sql``.

Requirements: 10.1, 10.2, 10.3, 10.4, 10.5.

Design principles
-----------------
* **Dependency injection / lazy import.** The sink accepts an injected Supabase
  client (or a ``get_client`` callable). The real ``supabase`` package is only
  imported inside the *default* client factory, so unit tests run with a mock
  and pass WITHOUT the ``supabase`` package or any network access.
* **Local storage is the source of truth.** The sink never raises into the
  self-learning loop. Rejected or permanently-failed writes are logged and
  retained in ``local_fallback`` so the loop continues without data loss.
* **The injected client** need only expose the supabase-py shape:
  ``client.table(name).insert(row).execute()``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from self_learning.performance_tracker import (
        PredictionRecord,
        PerformanceSnapshot,
    )

logger = logging.getLogger(__name__)


def _default_get_client():
    """
    Default client factory. Lazily imports the Supabase client wrapper so that
    importing this module never requires the ``supabase`` package.
    """
    from api.supabase_client import get_client  # lazy: pulls in supabase

    return get_client()


class SupabasePersistence:
    """
    Persist self-learning events to Supabase with validation, retry, and a
    non-fatal local fallback.

    Args:
        client: A pre-built Supabase client (dependency injection). Takes
            precedence over ``get_client`` when provided.
        get_client: A zero-arg callable returning a Supabase client. Defaults
            to a lazy factory that imports the real ``supabase`` package only
            when first used.
        max_retries: Number of *additional* attempts after the first failed
            write (R10.5 — "retry up to 3 times").
    """

    def __init__(
        self,
        client: Optional[Any] = None,
        get_client: Optional[Callable[[], Any]] = None,
        max_retries: int = 3,
    ):
        self._client = client
        self._get_client = get_client or _default_get_client
        self.max_retries = max_retries
        # Payloads retained locally because they were rejected (validation) or
        # could not be persisted after all retries. Source-of-truth safety net.
        self.local_fallback: list[dict] = []

    # -- client access ------------------------------------------------------
    @property
    def client(self) -> Any:
        """Return the injected client, building the default lazily on demand."""
        if self._client is None:
            self._client = self._get_client()
        return self._client

    # -- event: prediction --------------------------------------------------
    def on_prediction(
        self,
        record: "PredictionRecord",
        branch: Optional[str],
        scene_id: Optional[str],
    ) -> bool:
        """
        Persist one prediction row including grounding branch + scene_id.

        Rejects (does not write, retains locally) when branch or scene_id is
        missing/empty (R10.2). Returns True on successful write, else False.
        """
        row = {
            "question": _attr(record, "question"),
            "predicted": _attr(record, "predicted"),
            "actual": _attr(record, "actual"),
            "correct": _attr(record, "correct"),
            "score": _attr(record, "score"),
            "confidence": _attr(record, "confidence", 0.0),
            "branch": branch,
            "scene_id": scene_id,
        }

        missing = _first_missing(row, ("branch", "scene_id"))
        if missing is not None:
            logger.warning(
                "Rejecting prediction write: missing required field %r; "
                "retaining record locally.",
                missing,
            )
            self.local_fallback.append({"type": "prediction", "row": row})
            return False

        return self._write_with_retry("predictions", row, "prediction")

    # -- event: snapshot ----------------------------------------------------
    def on_snapshot(self, snapshot: "PerformanceSnapshot") -> bool:
        """Persist one performance-snapshot row including worst-streak fields."""
        streak = _attr(snapshot, "worst_streak", None)
        row = {
            "total_predictions": _attr(snapshot, "total_predictions"),
            "correct_predictions": _attr(snapshot, "correct_predictions"),
            "accuracy": _attr(snapshot, "accuracy"),
            "cumulative_score": _attr(snapshot, "cumulative_score"),
            "moving_avg_accuracy": _attr(snapshot, "moving_avg_accuracy"),
            "worst_streak_sum": _attr(streak, "worst_sum", None),
            "worst_streak_severity": _attr(streak, "severity", None),
            "needs_retraining": _attr(snapshot, "needs_retraining", False),
        }
        return self._write_with_retry("performance_snapshots", row, "snapshot")

    # -- event: training run ------------------------------------------------
    def on_training_run(self, log_entry: dict) -> bool:
        """
        Persist one training-run row: accept decision + pre/post val accuracy
        plus severity and streak fields (R10.4, R12.*).
        """
        metrics = log_entry.get("metrics", {}) or {}
        row = {
            "severity": log_entry.get("severity"),
            "streak_sum": log_entry.get("streak_sum"),
            "streak_length": log_entry.get("streak_length"),
            "misclassified_count": log_entry.get("misclassified_count"),
            "finetune_samples": log_entry.get("finetune_samples"),
            "learning_rate": log_entry.get("learning_rate"),
            "accepted": metrics.get("accepted", log_entry.get("accepted", False)),
            "pre_val_accuracy": metrics.get("pre_val_accuracy"),
            "post_val_accuracy": metrics.get("post_val_accuracy"),
            "metrics": metrics,
        }
        return self._write_with_retry("training_runs", row, "training_run")

    # -- internal write with retry + local fallback -------------------------
    def _write_with_retry(self, table: str, row: dict, row_type: str) -> bool:
        """
        Attempt the write, retrying up to ``max_retries`` times. Never raises;
        on permanent failure the payload is preserved locally and False is
        returned so the local loop continues (R10.5).
        """
        attempts = self.max_retries + 1  # 1 initial + N retries
        last_error: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                self.client.table(table).insert(row).execute()
                return True
            except Exception as exc:  # noqa: BLE001 - loop must never crash
                last_error = exc
                logger.debug(
                    "Supabase %s write attempt %d/%d failed: %s",
                    row_type, attempt, attempts, exc,
                )
        logger.error(
            "Supabase %s write failed after %d attempts (%s); "
            "retaining payload locally as source of truth.",
            row_type, attempts, last_error,
        )
        self.local_fallback.append({"type": row_type, "row": row})
        return False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a dataclass/object or a dict, with a default."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _first_missing(row: dict, required: tuple[str, ...]) -> Optional[str]:
    """Return the first required field that is None or empty-string, else None."""
    for field in required:
        value = row.get(field)
        if value is None or (isinstance(value, str) and value.strip() == ""):
            return field
    return None
