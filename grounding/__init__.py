"""Grounding subsystem for the Self-Learning Spatial Reasoning Agent.

Phase 1 turns a bare question into a grounded feature vector. This slice
implements Branch A (geometric grounding): the left/right answer is derived
from scene geometry (observer pose + object positions).
"""

from grounding.exceptions import UngroundableSample

__all__ = ["UngroundableSample"]
