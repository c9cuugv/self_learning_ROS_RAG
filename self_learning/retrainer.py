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
        model_dir: str = "./saved_models",
        validation_samples: list = None,
        sink: Optional[object] = None,
    ):
        self.model = model
        self.retriever = retriever
        self.tracker = tracker
        self.log_dir = log_dir
        self.model_dir = model_dir
        self.validation_samples = validation_samples or []
        # Optional persistence sink (e.g. SupabasePersistence). None by default
        # so existing behaviour/tests are unchanged when no sink is provided.
        self.sink = sink
        self._retrain_history: list[dict] = []
        
        # Best accuracy seen this session (for checkpoint gating)
        self._best_accuracy: float = 0.0
        self._accepted_count: int = 0
        self._rejected_count: int = 0
        
        # Measure initial accuracy if we have validation samples
        if self.validation_samples:
            initial_metrics = self.model.evaluate(self.validation_samples)
            self._best_accuracy = initial_metrics['accuracy']
            print(f"📊 Initial validation accuracy: {self._best_accuracy:.4f}")
    
    def check_and_retrain(self) -> Optional[dict]:
        """
        Check if retraining is needed and perform it if so.
        
        Returns:
            - Retraining metrics dict if retraining was performed
            - {'status': 'needs_more_data'} if plateau reached
            - {'status': 'cooldown'} if in cooldown
            - None if no retraining needed
        """
        # Check plateau first
        if self.tracker.data_plateau_reached:
            return {"status": "needs_more_data"}
        
        # Check cooldown
        if self.tracker.in_cooldown:
            return {"status": "cooldown"}
        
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
            # Measure pre-fine-tune accuracy on validation set
            pre_accuracy = 0.0
            if self.validation_samples:
                pre_metrics = self.model.evaluate(self.validation_samples)
                pre_accuracy = pre_metrics['accuracy']
                print(f"   Pre-fine-tune validation accuracy: {pre_accuracy:.4f}")
            
            metrics = self.model.fine_tune(
                unique_samples,
                learning_rate=lr,
            )
            
            # Measure post-fine-tune accuracy on validation set
            post_accuracy = 0.0
            accepted = False
            if self.validation_samples:
                post_metrics = self.model.evaluate(self.validation_samples)
                post_accuracy = post_metrics['accuracy']
                metrics['pre_val_accuracy'] = pre_accuracy
                metrics['post_val_accuracy'] = post_accuracy
                print(f"   Post-fine-tune validation accuracy: {post_accuracy:.4f}")
                
                # Only save if we improved over the session's best
                if post_accuracy > self._best_accuracy:
                    self._best_accuracy = post_accuracy
                    self._accepted_count += 1
                    accepted = True
                    self.model.save(self.model_dir)
                    print(f"   ✅ Improvement! Model saved (best: {self._best_accuracy:.4f})")
                else:
                    self._rejected_count += 1
                    # Roll back: reload the previous best checkpoint
                    self.model.load(self.model_dir)
                    print(
                        f"   ❌ No improvement ({post_accuracy:.4f} <= {self._best_accuracy:.4f}). "
                        f"Rolled back to previous checkpoint."
                    )
            else:
                # No validation samples — always persist (legacy behavior)
                self.model.save(self.model_dir)
                accepted = True
                print(f"   Model persisted to {self.model_dir}")
            
            metrics['accepted'] = accepted
        else:
            metrics = {"fine_tune_accuracy": 0, "fine_tune_samples": 0, "accepted": False}
            post_accuracy = 0.0
        
        # Step 4: Mark as retrained in tracker (with accuracy for plateau detection)
        self.tracker.mark_retrained(
            post_retrain_accuracy=post_accuracy if self.validation_samples else None
        )
        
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
            "best_accuracy": self._best_accuracy,
        }
        self._retrain_history.append(log_entry)
        self._save_log(log_entry)
        
        # Emit the completed training run to the optional persistence sink.
        # The validation-gate decision above is unchanged; this only reports it.
        # log_entry carries severity + streak fields, and metrics carries the
        # accept decision and pre/post validation accuracy.
        if self.sink is not None:
            try:
                self.sink.on_training_run(log_entry)
            except Exception:  # noqa: BLE001 - loop must never crash on persistence
                pass
        
        print(f"{'✅' if metrics.get('accepted') else '⏭️ '} Retraining complete. Metrics: {metrics}")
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
        
        lines = [
            f"Total retraining events: {self.retrain_count}",
            f"  Accepted (model improved): {self._accepted_count}",
            f"  Rejected (rolled back):    {self._rejected_count}",
            f"  Best validation accuracy:  {self._best_accuracy:.4f}",
            f"  Plateau reached:           {self.tracker.data_plateau_reached}",
        ]
        for i, entry in enumerate(self._retrain_history, 1):
            accepted_str = '✅' if entry.get('metrics', {}).get('accepted') else '❌'
            lines.append(
                f"  {i}. {entry['timestamp']} | "
                f"severity: {entry['severity']} | "
                f"streak: {entry['streak_sum']} | "
                f"samples: {entry['finetune_samples']} | "
                f"{accepted_str}"
            )
        
        return "\n".join(lines)
