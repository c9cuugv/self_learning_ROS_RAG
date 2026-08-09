"""
Data Processor for Spatial Reasoning Dataset.

Parses the sims_vsi_spatial_data.csv file, extracts structured features
from the conversation JSON, and prepares train/val/test splits.
"""

import ast
import csv
import re
import os
import json
import random
from dataclasses import dataclass, field, asdict
from typing import Optional, Literal

import numpy as np


# ---------------------------------------------------------------------------
# Grounding data structures (Phase 1)
# ---------------------------------------------------------------------------

# The grounding branch selected by the data-availability spike.
Branch = Literal["A_geometry", "B_vision", "C_ungrounded"]


@dataclass
class ScenePose:
    """Branch A: observer/camera pose + target position in the world frame.

    All vectors are (x, y, z) tuples in world coordinates. ``facing_dir`` is
    the direction the observer faces (not necessarily unit length) and
    ``up_dir`` is the world up axis used to fix handedness.
    """
    observer_pos: tuple[float, float, float]
    facing_dir: tuple[float, float, float]
    up_dir: tuple[float, float, float]
    target_pos: tuple[float, float, float]


@dataclass
class GroundingPayload:
    """What the extractor / loader was able to obtain for a sample.

    ``available == False`` marks the sample as ungroundable (Branch C for that
    sample); such samples must never reach the model.
    """
    branch: Branch
    pose: Optional[ScenePose] = None            # Branch A
    frame_embedding: Optional[np.ndarray] = None  # Branch B (vision encoder out)
    available: bool = True                        # False => ungroundable


@dataclass
class GroundedFeatureVector:
    """Model input: text embedding concatenated with grounding features.

    ``text_emb`` may be an empty array when no text encoder is configured
    (geometry-only operation); ``concat()`` then returns the grounding
    features alone. Concatenation order is always text first, grounding
    second (Requirement 5.1).
    """
    text_emb: np.ndarray
    grounding_feats: np.ndarray
    branch: Branch

    def concat(self) -> np.ndarray:
        text = np.asarray(self.text_emb, dtype=float).ravel()
        feats = np.asarray(self.grounding_feats, dtype=float).ravel()
        return np.concatenate([text, feats])


@dataclass
class SpatialSample:
    """A single spatial reasoning Q&A sample."""
    id: str
    question: str
    answer: str  # 'left' or 'right'
    observer_object: str  # Object the observer is standing by
    facing_object: str    # Object the observer is facing
    target_object: str    # Object being asked about
    question_type: str
    video_path: str = ""
    source_file: str = ""
    # --- new grounding fields (additive, backward-compatible) ---
    scene_id: str = ""                                # links sample to a scene/room
    grounding: Optional[GroundingPayload] = None      # attached by extractor/loader


def extract_spatial_features(question: str) -> dict:
    """
    Extract observer, facing, and target objects from a spatial question.
    
    Pattern: "If I am standing by {observer} and facing {facing},
              is {target} to the left or the right of {facing}?"
    
    Returns dict with keys: observer_object, facing_object, target_object
    """
    # Pattern 1: standard format
    pattern = (
        r"If I am standing by (?:the )?(.+?) and facing (?:the )?(.+?), "
        r"is (?:the )?(.+?) to the left or the right of"
    )
    match = re.search(pattern, question, re.IGNORECASE)
    
    if match:
        return {
            "observer_object": match.group(1).strip().lower(),
            "facing_object": match.group(2).strip().lower(),
            "target_object": match.group(3).strip().lower(),
        }
    
    return {
        "observer_object": "unknown",
        "facing_object": "unknown",
        "target_object": "unknown",
    }


def parse_conversation(conv_str: str) -> tuple[str, str]:
    """
    Parse the conversation string to extract question and answer.
    
    The conversation is stored as a Python list of dicts in string form.
    Note: The CSV format uses newlines between dicts instead of commas,
    so we fix that before parsing.
    
    Returns: (question_text, answer_text)
    """
    try:
        # Fix missing commas between dicts: "}\n {" → "}, {"
        fixed = re.sub(r'\}\s*\n\s*\{', '}, {', conv_str)
        
        # The conversation string is a Python literal
        conv_list = ast.literal_eval(fixed)
        
        question = ""
        answer = ""
        
        for turn in conv_list:
            if turn.get("from") == "human":
                value = turn.get("value") or ""
                # Remove <image> tag and video frame prefix
                value = re.sub(r"<image>", "", value)
                value = re.sub(r"These are frames of a video\.\s*\n?", "", value)
                value = re.sub(
                    r"Please answer the question using a single word or phrase\.",
                    "",
                    value,
                )
                question = value.strip()
            elif turn.get("from") == "gpt":
                answer = (turn.get("value") or "").strip().lower()
        
        return question, answer
    except (ValueError, SyntaxError) as e:
        return "", ""


def load_dataset(
    csv_path: str,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> list[SpatialSample]:
    """
    Load and parse the spatial reasoning dataset from CSV.
    
    Args:
        csv_path: Path to the sims_vsi_spatial_data.csv file
        max_samples: Optional limit on number of samples to load
        seed: Random seed for reproducibility
    
    Returns:
        List of SpatialSample objects
    """
    samples = []
    
    # Handle the large CSV with increased field size limit
    csv.field_size_limit(2**31 - 1)
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        
        for i, row in enumerate(reader):
            if max_samples and i >= max_samples:
                break
            
            conv_str = row.get("conversations", "")
            question, answer = parse_conversation(conv_str)
            
            # Skip invalid samples
            if not question or answer not in ("left", "right"):
                continue
            
            features = extract_spatial_features(question)
            
            sample = SpatialSample(
                id=row.get("id", f"sample_{i}"),
                question=question,
                answer=answer,
                observer_object=features["observer_object"],
                facing_object=features["facing_object"],
                target_object=features["target_object"],
                question_type=row.get("question_type", "unknown"),
                video_path=row.get("video", ""),
                source_file=row.get("source_file", ""),
            )
            samples.append(sample)
    
    return samples


def split_dataset(
    samples: list[SpatialSample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[SpatialSample], list[SpatialSample], list[SpatialSample]]:
    """
    Split dataset into train/val/test sets.
    
    Returns: (train_samples, val_samples, test_samples)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    random.seed(seed)
    shuffled = samples.copy()
    random.shuffle(shuffled)
    
    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    return (
        shuffled[:train_end],
        shuffled[train_end:val_end],
        shuffled[val_end:],
    )


def get_unique_objects(samples: list[SpatialSample]) -> dict:
    """Get all unique objects mentioned in the dataset."""
    observers = set()
    facings = set()
    targets = set()
    
    for s in samples:
        observers.add(s.observer_object)
        facings.add(s.facing_object)
        targets.add(s.target_object)
    
    return {
        "observer_objects": sorted(observers),
        "facing_objects": sorted(facings),
        "target_objects": sorted(targets),
        "all_objects": sorted(observers | facings | targets),
    }


def dataset_stats(samples: list[SpatialSample]) -> dict:
    """Compute basic statistics about the dataset."""
    left_count = sum(1 for s in samples if s.answer == "left")
    right_count = sum(1 for s in samples if s.answer == "right")
    
    question_types = {}
    for s in samples:
        question_types[s.question_type] = question_types.get(s.question_type, 0) + 1
    
    objects = get_unique_objects(samples)
    
    return {
        "total_samples": len(samples),
        "left_count": left_count,
        "right_count": right_count,
        "left_ratio": left_count / len(samples) if samples else 0,
        "right_ratio": right_count / len(samples) if samples else 0,
        "question_types": question_types,
        "unique_objects_count": len(objects["all_objects"]),
    }


if __name__ == "__main__":
    # Quick test with a small sample
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(project_root, "sims_vsi_spatial_data.csv")
    
    print(f"Loading dataset from: {csv_path}")
    samples = load_dataset(csv_path, max_samples=1000)
    
    print(f"\nLoaded {len(samples)} samples")
    print(f"\nSample 0:")
    print(f"  Question: {samples[0].question}")
    print(f"  Answer: {samples[0].answer}")
    print(f"  Observer: {samples[0].observer_object}")
    print(f"  Facing: {samples[0].facing_object}")
    print(f"  Target: {samples[0].target_object}")
    
    stats = dataset_stats(samples)
    print(f"\nDataset Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    
    train, val, test = split_dataset(samples)
    print(f"\nSplits: train={len(train)}, val={len(val)}, test={len(test)}")
