"""
RAG-Enhanced Model for Spatial Reasoning.

Combines the base ML model with RAG retrieval for ensemble predictions.
The model uses both its trained classifier and retrieved similar examples
to make final predictions.
"""

from typing import Optional

from models.base_model import SpatialReasoningModel
from rag.retriever import SpatialRetriever
from data.processor import SpatialSample


class RAGSpatialModel:
    """
    Ensemble model combining base ML model + RAG retrieval.
    
    Prediction strategy:
    1. Base model makes a prediction with confidence
    2. RAG retriever finds similar examples and votes
    3. Weighted combination produces final prediction
    
    Weight formula:
        final_score = (base_weight * base_conf) + (rag_weight * rag_conf)
    """
    
    def __init__(
        self,
        base_model: SpatialReasoningModel,
        retriever: SpatialRetriever,
        base_weight: float = 0.6,
        rag_weight: float = 0.4,
    ):
        self.base_model = base_model
        self.retriever = retriever
        self.base_weight = base_weight
        self.rag_weight = rag_weight
    
    def predict(
        self,
        question: str,
        use_rag: bool = True,
    ) -> tuple[str, float, dict]:
        """
        Make an ensemble prediction.
        
        Args:
            question: Spatial reasoning question
            use_rag: Whether to use RAG retrieval
        
        Returns:
            Tuple of (prediction, confidence, details)
            details contains breakdown of base model and RAG contributions
        """
        # Base model prediction
        base_pred, base_conf = self.base_model.predict(question)
        
        details = {
            "base_prediction": base_pred,
            "base_confidence": base_conf,
        }
        
        if not use_rag:
            return base_pred, base_conf, details
        
        # RAG retrieval prediction
        rag_pred, rag_conf = self.retriever.get_rag_prediction(question)
        details["rag_prediction"] = rag_pred
        details["rag_confidence"] = rag_conf
        
        # If both agree, boost confidence
        if base_pred == rag_pred:
            final_pred = base_pred
            final_conf = min(
                1.0,
                self.base_weight * base_conf + self.rag_weight * rag_conf
            )
            details["agreement"] = True
        else:
            # Disagreement: use weighted scores
            base_score = self.base_weight * base_conf
            rag_score = self.rag_weight * rag_conf
            
            if base_score >= rag_score:
                final_pred = base_pred
                final_conf = base_score / (base_score + rag_score)
            else:
                final_pred = rag_pred
                final_conf = rag_score / (base_score + rag_score)
            
            details["agreement"] = False
        
        details["final_confidence"] = final_conf
        return final_pred, final_conf, details
    
    def predict_batch(
        self,
        questions: list[str],
        use_rag: bool = True,
    ) -> list[tuple[str, float, dict]]:
        """Predict for a batch of questions."""
        return [self.predict(q, use_rag=use_rag) for q in questions]
    
    def evaluate(
        self,
        samples: list[SpatialSample],
        use_rag: bool = True,
    ) -> dict:
        """
        Evaluate the RAG model on test samples.
        
        Returns metrics comparing base-only vs RAG-enhanced accuracy.
        """
        correct_base = 0
        correct_rag = 0
        agreements = 0
        
        for sample in samples:
            pred, conf, details = self.predict(
                sample.question, use_rag=use_rag
            )
            
            if details["base_prediction"] == sample.answer:
                correct_base += 1
            if pred == sample.answer:
                correct_rag += 1
            if details.get("agreement", True):
                agreements += 1
        
        n = len(samples)
        return {
            "base_accuracy": correct_base / n if n > 0 else 0,
            "rag_accuracy": correct_rag / n if n > 0 else 0,
            "improvement": (correct_rag - correct_base) / n if n > 0 else 0,
            "agreement_rate": agreements / n if n > 0 else 0,
            "total_samples": n,
        }
