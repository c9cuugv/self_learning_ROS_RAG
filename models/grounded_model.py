"""Grounded Spatial Model — classifier over the combined feature vector.

Unlike the text-only ``SpatialReasoningModel`` in ``models/base_model.py`` (kept
unchanged), this model predicts over ``GroundedFeatureVector.concat()`` built by
a :class:`GroundedFeatureExtractor`. It therefore receives the spatial signal
(geometry) the legacy model never saw.

Key contract points (Requirements 6 and 7):
- ``predict`` accepts a :class:`SpatialSample`, never bare question text.
- The training feature matrix excludes every ungroundable sample.
- Prediction on an ungroundable sample raises ``UngroundableSample`` without
  mutating loaded model state.
- Held-out accuracy > 0.60 is the "successfully grounded" gate.

The model deliberately avoids importing sentence-transformers / torch so it runs
on geometry features alone; a text encoder can be supplied via the extractor to
add an (optional) text segment.
"""

import json
import os
from typing import Optional

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier

from data.processor import SpatialSample
from grounding.exceptions import UngroundableSample
from grounding.feature_extractor import GroundedFeatureExtractor

LABEL_MAP = {"left": 0, "right": 1}
INV_LABEL_MAP = {0: "left", 1: "right"}

# The success gate: held-out accuracy must be strictly greater than this.
GROUNDING_SUCCESS_THRESHOLD = 0.60


class GroundedSpatialModel:
    """sklearn classifier trained over grounded (geometry) feature vectors."""

    def __init__(
        self,
        extractor: GroundedFeatureExtractor,
        classifier_type: str = "mlp",
        random_state: int = 42,
    ):
        self.extractor = extractor
        self.classifier_type = classifier_type
        self.random_state = random_state
        self._classifier = None
        self._is_trained = False

    # ------------------------------------------------------------------
    # classifier factory
    # ------------------------------------------------------------------
    def _create_classifier(self):
        if self.classifier_type == "logistic":
            return LogisticRegression(
                max_iter=1000, random_state=self.random_state, C=1.0, solver="lbfgs"
            )
        if self.classifier_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                random_state=self.random_state,
                learning_rate="adaptive",
                learning_rate_init=0.001,
            )
        raise ValueError(f"Unknown classifier type: {self.classifier_type}")

    # ------------------------------------------------------------------
    # feature matrix construction (excludes ungroundable samples)
    # ------------------------------------------------------------------
    def build_training_matrix(self, samples: list[SpatialSample]):
        """Return ``(X, y, kept)`` for the groundable subset of ``samples``.

        Any sample whose grounding payload is unavailable, missing, or whose
        pose is invalid is excluded (Requirements 6.2, 7.1, 7.3). ``kept`` is
        the list of samples that made it into the matrix.
        """
        rows: list[np.ndarray] = []
        labels: list[int] = []
        kept: list[SpatialSample] = []
        for s in samples:
            if s.answer not in LABEL_MAP:
                continue
            if s.grounding is None or not s.grounding.available:
                continue
            try:
                vec = self.extractor.extract(s).concat()
            except UngroundableSample:
                continue
            rows.append(vec)
            labels.append(LABEL_MAP[s.answer])
            kept.append(s)
        if not rows:
            return np.empty((0, 0)), np.empty((0,), dtype=int), kept
        return np.vstack(rows), np.asarray(labels, dtype=int), kept

    # ------------------------------------------------------------------
    # train / predict / evaluate
    # ------------------------------------------------------------------
    def train(
        self,
        samples: list[SpatialSample],
        val_samples: Optional[list[SpatialSample]] = None,
    ) -> dict:
        X, y, kept = self.build_training_matrix(samples)
        if X.shape[0] == 0:
            raise ValueError("No groundable samples to train on.")

        self._classifier = self._create_classifier()
        self._classifier.fit(X, y)
        self._is_trained = True

        train_acc = accuracy_score(y, self._classifier.predict(X))
        metrics = {
            "train_accuracy": float(train_acc),
            "train_samples": len(kept),
            "excluded_samples": len(samples) - len(kept),
            "feature_dim": int(X.shape[1]),
        }
        if val_samples:
            val_metrics = self.evaluate(val_samples)
            metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
        return metrics

    def predict(self, sample: SpatialSample) -> tuple[str, float]:
        """Predict left/right for a full sample.

        Rejects bare text (Requirement 6.1) and declines ungroundable samples
        (Requirement 6.4) without mutating model state.
        """
        if not self._is_trained:
            raise RuntimeError("Model is not trained yet. Call train() first.")
        if not isinstance(sample, SpatialSample):
            raise TypeError(
                "GroundedSpatialModel.predict requires a SpatialSample, not bare "
                "question text."
            )
        if sample.grounding is None or not sample.grounding.available:
            raise UngroundableSample(sample.id, "sample has no available grounding payload")

        # extractor.extract may raise UngroundableSample; propagate without mutating state.
        vec = self.extractor.extract(sample).concat().reshape(1, -1)
        pred_label = int(self._classifier.predict(vec)[0])
        try:
            proba = self._classifier.predict_proba(vec)[0]
            confidence = float(np.max(proba))
        except AttributeError:
            confidence = 0.5
        return INV_LABEL_MAP[pred_label], confidence

    def evaluate(self, samples: list[SpatialSample]) -> dict:
        """Evaluate on the groundable subset; ungroundable samples are excluded."""
        if not self._is_trained:
            raise RuntimeError("Model is not trained yet.")
        X, y, kept = self.build_training_matrix(samples)
        if X.shape[0] == 0:
            return {"accuracy": 0.0, "samples": 0, "excluded_samples": len(samples)}
        pred = self._classifier.predict(X)
        acc = accuracy_score(y, pred)
        report = classification_report(
            y, pred, labels=[0, 1], target_names=["left", "right"], output_dict=True,
            zero_division=0,
        )
        return {
            "accuracy": float(acc),
            "samples": len(kept),
            "excluded_samples": len(samples) - len(kept),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "classification_report": report,
        }

    def held_out_accuracy(self, samples: list[SpatialSample]) -> float:
        """Held-out accuracy = fraction of groundable held-out samples matched."""
        return float(self.evaluate(samples)["accuracy"])

    def is_successfully_grounded(self, samples: list[SpatialSample]) -> bool:
        """True only when held-out accuracy is strictly > 0.60 (Requirement 6.6)."""
        return self.held_out_accuracy(samples) > GROUNDING_SUCCESS_THRESHOLD

    # ------------------------------------------------------------------
    # fine-tune / save / load (preserve base-model contract)
    # ------------------------------------------------------------------
    def fine_tune(self, new_samples: list[SpatialSample], learning_rate: float = 0.0005) -> dict:
        if not self._is_trained:
            raise RuntimeError("Model is not trained yet.")
        X, y, kept = self.build_training_matrix(new_samples)
        if X.shape[0] == 0:
            return {"fine_tune_accuracy": 0.0, "fine_tune_samples": 0}
        if self.classifier_type == "mlp":
            self._classifier.learning_rate_init = learning_rate
            self._classifier.partial_fit(X, y)
        else:
            self._classifier.set_params(warm_start=True, C=0.5)
            self._classifier.fit(X, y)
        acc = accuracy_score(y, self._classifier.predict(X))
        return {"fine_tune_accuracy": float(acc), "fine_tune_samples": len(kept)}

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self._classifier, os.path.join(directory, "classifier.joblib"))
        meta = {
            "classifier_type": self.classifier_type,
            "is_trained": self._is_trained,
            "branch": self.extractor.branch,
        }
        with open(os.path.join(directory, "model_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, directory: str):
        with open(os.path.join(directory, "model_meta.json"), "r") as f:
            meta = json.load(f)
        self.classifier_type = meta["classifier_type"]
        self._is_trained = meta["is_trained"]
        self._classifier = joblib.load(os.path.join(directory, "classifier.joblib"))

    @property
    def is_trained(self) -> bool:
        return self._is_trained
