"""Grounded feature extraction (Branch A path).

Turns a :class:`SpatialSample` carrying a Branch A grounding payload into a
:class:`GroundedFeatureVector` whose ``concat()`` is a fixed-dimensionality
model input (text embedding first, geometry features second).

The text embedding is optional/additive: when no ``text_encoder`` is configured
the text segment is an empty array and the model operates on geometry features
alone. This keeps the whole pipeline runnable without torch or
sentence-transformers.
"""

from typing import Optional

import numpy as np

from data.processor import Branch, GroundedFeatureVector, SpatialSample
from grounding.exceptions import UngroundableSample
from grounding.geometry import geometry_features


class GroundedFeatureExtractor:
    """Produce a :class:`GroundedFeatureVector` for a sample per the selected branch.

    Branch A: deterministic geometry features from ``sample.grounding.pose``.
    Branch C (or missing/invalid payload): raises :class:`UngroundableSample`;
    no vector is ever emitted so ungroundable data cannot reach the model.
    """

    def __init__(
        self,
        branch: Branch = "A_geometry",
        text_encoder=None,
        vision_encoder=None,
    ):
        self.branch = branch
        self.text_encoder = text_encoder      # optional; existing MiniLM when configured
        self.vision_encoder = vision_encoder  # Branch B only (not in this slice)

    def _text_embedding(self, question: str) -> np.ndarray:
        if self.text_encoder is None:
            # Geometry-only operation: empty text segment.
            return np.zeros(0, dtype=float)
        emb = self.text_encoder.encode([question])[0]
        return np.asarray(emb, dtype=float).ravel()

    def extract(self, sample: SpatialSample) -> GroundedFeatureVector:
        """Extract the combined feature vector for ``sample``.

        Raises :class:`UngroundableSample` for Branch C decisions and for
        Branch A/B samples with an unavailable or invalid grounding payload.
        """
        if self.branch == "C_ungrounded":
            raise UngroundableSample(sample.id, "grounding decision is Branch C")

        payload = sample.grounding
        if payload is None:
            raise UngroundableSample(sample.id, "no grounding payload attached")
        if not payload.available:
            raise UngroundableSample(sample.id, "grounding payload marked unavailable")

        if self.branch == "A_geometry":
            if payload.pose is None:
                raise UngroundableSample(sample.id, "Branch A payload has no ScenePose")
            # geometry_features raises UngroundableSample for invalid / undefined poses.
            feats = geometry_features(payload.pose, sample.id)
            text_emb = self._text_embedding(sample.question)
            return GroundedFeatureVector(text_emb, feats, "A_geometry")

        if self.branch == "B_vision":
            raise NotImplementedError(
                "Branch B vision grounding is not implemented in this slice"
            )

        raise UngroundableSample(sample.id, f"unknown branch {self.branch!r}")
