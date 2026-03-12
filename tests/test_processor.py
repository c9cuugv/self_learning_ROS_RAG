"""Tests for Data Processor."""

import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.processor import (
    extract_spatial_features,
    parse_conversation,
    load_dataset,
    split_dataset,
    dataset_stats,
    SpatialSample,
)


class TestExtractSpatialFeatures:
    """Test spatial feature extraction from questions."""
    
    def test_standard_question(self):
        q = ("If I am standing by the fridge and facing the sofa, "
             "is the tv stand to the left or the right of the sofa?")
        result = extract_spatial_features(q)
        assert result["observer_object"] == "fridge"
        assert result["facing_object"] == "sofa"
        assert result["target_object"] == "tv stand"
    
    def test_question_with_the(self):
        q = ("If I am standing by the dining table and facing the bed, "
             "is the microwave to the left or the right of the bed?")
        result = extract_spatial_features(q)
        assert result["observer_object"] == "dining table"
        assert result["facing_object"] == "bed"
        assert result["target_object"] == "microwave"
    
    def test_compound_object_names(self):
        q = ("If I am standing by the counter top and facing the tv stand, "
             "is the house plant to the left or the right of the tv stand?")
        result = extract_spatial_features(q)
        assert result["observer_object"] == "counter top"
        assert result["facing_object"] == "tv stand"
        assert result["target_object"] == "house plant"
    
    def test_invalid_question(self):
        result = extract_spatial_features("This is not a spatial question")
        assert result["observer_object"] == "unknown"
        assert result["facing_object"] == "unknown"
        assert result["target_object"] == "unknown"


class TestParseConversation:
    """Test conversation string parsing."""
    
    def test_valid_conversation(self):
        conv = (
            "[{'from': 'human', 'pwdvalue': None, 'task': 'vsi_test', "
            "'value': '<image>These are frames of a video.\\n"
            "If I am standing by the fridge and facing the sofa, "
            "is the tv to the left or the right of the sofa?\\n"
            "Please answer the question using a single word or phrase.'}, "
            "{'from': 'gpt', 'pwdvalue': None, 'task': None, "
            "'value': 'left'}]"
        )
        question, answer = parse_conversation(conv)
        assert "fridge" in question
        assert answer == "left"
    
    def test_invalid_conversation(self):
        question, answer = parse_conversation("invalid string")
        assert question == ""
        assert answer == ""
    
    def test_empty_string(self):
        question, answer = parse_conversation("")
        assert question == ""
        assert answer == ""


class TestSplitDataset:
    """Test dataset splitting."""
    
    def test_split_ratios(self):
        samples = [
            SpatialSample(
                id=f"s{i}", question=f"q{i}", answer="left",
                observer_object="a", facing_object="b",
                target_object="c", question_type="test"
            )
            for i in range(100)
        ]
        
        train, val, test = split_dataset(
            samples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1
        )
        
        assert len(train) == 80
        assert len(val) == 10
        assert len(test) == 10
    
    def test_deterministic_split(self):
        samples = [
            SpatialSample(
                id=f"s{i}", question=f"q{i}", answer="left",
                observer_object="a", facing_object="b",
                target_object="c", question_type="test"
            )
            for i in range(50)
        ]
        
        train1, _, _ = split_dataset(samples, seed=42)
        train2, _, _ = split_dataset(samples, seed=42)
        
        assert [s.id for s in train1] == [s.id for s in train2]
    
    def test_no_overlap(self):
        samples = [
            SpatialSample(
                id=f"s{i}", question=f"q{i}", answer="right",
                observer_object="a", facing_object="b",
                target_object="c", question_type="test"
            )
            for i in range(100)
        ]
        
        train, val, test = split_dataset(samples)
        
        train_ids = set(s.id for s in train)
        val_ids = set(s.id for s in val)
        test_ids = set(s.id for s in test)
        
        assert len(train_ids & val_ids) == 0
        assert len(train_ids & test_ids) == 0
        assert len(val_ids & test_ids) == 0


class TestDatasetStats:
    """Test dataset statistics computation."""
    
    def test_balanced_stats(self):
        samples = [
            SpatialSample(
                id=f"s{i}", question=f"q{i}",
                answer="left" if i % 2 == 0 else "right",
                observer_object="a", facing_object="b",
                target_object="c", question_type="test"
            )
            for i in range(100)
        ]
        
        stats = dataset_stats(samples)
        assert stats["total_samples"] == 100
        assert stats["left_count"] == 50
        assert stats["right_count"] == 50
        assert abs(stats["left_ratio"] - 0.5) < 0.01
