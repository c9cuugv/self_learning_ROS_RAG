"""
Retrainer for Self-Learning Agent.

When Kadane's algorithm detects a bad performance streak, the retrainer:
1. Collects misclassified examples from the streak
2. Uses RAG to find similar correctly-answered examples
3. Fine-tunes the model on the combined dataset
4. Adjusts the learning rate based on streak severity
"""

import os
import json
from typing import Optional
from datetime import datetime

from data.processor import SpatialSample
from models.base_model import SpatialReasoningModel
from rag.retriever import SpatialRetriever
from self_learning.performance_tracker import PerformanceTracker, PredictionRecord
from self_learning.kadanes import StreakResult


class SelfLearningRetrainer:
    """
    Handles model retraining when Kadane's algorithm detects degradation.
    
    The retraining strategy is adaptive:
    - Minor streaks: Light fine-tuning with small learning rate
    - Critical streaks: Aggressive fine-tuning with more samples
    - Severe streaks: Full retrain consideration
    """
    
    # Learning rate mapping based on streak severity
    SEVERITY_LR = {
        "minor": 0.0001,
        "warning": 0.0005,
        "critical": 0.001,
        "severe": 0.002,
    }
    
    # Number of RAG examples to retrieve per misclassified sample
    SEVERITY_RAG_K = {
        "minor": 3,
        "warning": 5,
        "critical": 8,
        "severe": 10,
    }
    
    def __init__(
        self,
        model: SpatialReasoningModel,
        retriever: SpatialRetriever,
        tracker: PerformanceTracker,
        log_dir: str = "./retrain_logs",
    ):
        self.model = model
        self.retriever = retriever
        self.tracker = tracker
        self.log_dir = log_dir
        self._retrain_history: list[dict] = []
    
    def check_and_retrain(self) -> Optional[dict]:
        """
        Check if retraining is needed and perform it if so.
        
        Returns:
            Retraining metrics dict if retraining was performed, None otherwise
        """
        if not self.tracker.should_retrain():
            return None
        
        streak = self.tracker.get_worst_streak()
        print(f"\n⚠️  Bad streak detected: {streak}")
        print(f"   Severity: {streak.severity}")
        
        return self.retrain(streak)
    
    def retrain(self, streak: StreakResult) -> dict:
        """
        Perform retraining based on a detected bad streak.
        
        Steps:
        1. Collect misclassified predictions from the streak window
        2. Retrieve similar correct examples via RAG
        3. Build fine-tuning dataset
        4. Fine-tune the model
        5. Log the retraining event
        
        Args:
            streak: The detected bad streak
        
        Returns:
            Dictionary with retraining metrics
        """
        severity = streak.severity
        lr = self.SEVERITY_LR.get(severity, 0.0005)
        rag_k = self.SEVERITY_RAG_K.get(severity, 5)
        
        print(f"🔄 Starting retraining (severity: {severity}, lr: {lr})")
        
        # Step 1: Get misclassified samples
        misclassified = self.tracker.get_misclassified_samples()
        print(f"   Misclassified samples: {len(misclassified)}")
        
        # Step 2: Build fine-tuning samples
        finetune_samples = []
        
        for record in misclassified:
            # Create corrected sample
            finetune_samples.append(SpatialSample(
                id=f"retrain_{record.timestamp}",
                question=record.question,
                answer=record.actual,  # Use the CORRECT answer
                observer_object="",
                facing_object="",
                target_object="",
                question_type="retrain",
            ))
            
            # Retrieve similar correctly-answered examples
            similar = self.retriever.retrieve(
                record.question, top_k=rag_k
            )
            for sim in similar:
                finetune_samples.append(SpatialSample(
                    id=f"rag_similar_{hash(sim['question'])}",
                    question=sim["question"],
                    answer=sim["answer"],
                    observer_object=sim.get("observer_object", ""),
                    facing_object=sim.get("facing_object", ""),
                    target_object=sim.get("target_object", ""),
                    question_type="rag_retrieved",
                ))
        
        # Deduplicate
        seen = set()
        unique_samples = []
        for s in finetune_samples:
            key = s.question
            if key not in seen:
                seen.add(key)
                unique_samples.append(s)
        
        print(f"   Fine-tuning dataset: {len(unique_samples)} unique samples")
        
        # Step 3: Fine-tune
        if unique_samples:
            metrics = self.model.fine_tune(
                unique_samples,
                learning_rate=lr,
            )
        else:
            metrics = {"fine_tune_accuracy": 0, "fine_tune_samples": 0}
        
        # Step 4: Mark as retrained in tracker
        self.tracker.mark_retrained()
        
        # Step 5: Log the event
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "severity": severity,
            "streak_sum": streak.worst_sum,
            "streak_length": streak.streak_length,
            "misclassified_count": len(misclassified),
            "finetune_samples": len(unique_samples),
            "learning_rate": lr,
            "metrics": metrics,
        }
        self._retrain_history.append(log_entry)
        self._save_log(log_entry)
        
        print(f"✅ Retraining complete. Metrics: {metrics}")
        return log_entry
    
    def _save_log(self, entry: dict):
        """Save retraining log to disk."""
        os.makedirs(self.log_dir, exist_ok=True)
        log_file = os.path.join(self.log_dir, "retrain_log.jsonl")
        
        with open(log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
    
    @property
    def retrain_count(self) -> int:
        """Total number of retraining events."""
        return len(self._retrain_history)
    
    def get_retrain_summary(self) -> str:
        """Get a summary of all retraining events."""
        if not self._retrain_history:
            return "No retraining events yet."
        
        lines = [f"Total retraining events: {self.retrain_count}"]
        for i, entry in enumerate(self._retrain_history, 1):
            lines.append(
                f"  {i}. {entry['timestamp']} | "
                f"severity: {entry['severity']} | "
                f"streak: {entry['streak_sum']} | "
                f"samples: {entry['finetune_samples']}"
            )
        
        return "\n".join(lines)
