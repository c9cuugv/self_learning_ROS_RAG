"""
RAG Retriever for Spatial Reasoning.

Retrieves similar spatial Q&A pairs from the vector store and
provides context for enhanced predictions.
"""

from typing import Optional
from rag.vector_store import SpatialVectorStore


class SpatialRetriever:
    """
    Retriever that finds similar spatial scenarios for RAG.
    
    Uses the vector store to find similar Q&A pairs and provides
    them as context for the ensemble predictor.
    """
    
    def __init__(
        self,
        vector_store: SpatialVectorStore,
        top_k: int = 5,
        min_similarity: float = 0.3,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        self.min_similarity = min_similarity
    
    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Retrieve similar spatial Q&A pairs.
        
        Args:
            question: The spatial question
            top_k: Override default top_k
        
        Returns:
            List of similar Q&A dicts with similarity scores
        """
        k = top_k or self.top_k
        return self.vector_store.query(
            question=question,
            n_results=k,
            min_similarity=self.min_similarity,
        )
    
    def get_rag_prediction(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> tuple[str, float]:
        """
        Get a prediction based purely on RAG retrieval (majority vote).
        
        Args:
            question: The spatial question
            top_k: Number of similar examples to retrieve
        
        Returns:
            Tuple of (prediction, confidence)
        """
        dist = self.vector_store.get_answer_distribution(
            question=question,
            n_results=top_k or self.top_k,
        )
        
        if dist["total_retrieved"] == 0:
            return "right", 0.0  # Default fallback
        
        prediction = "left" if dist["left_ratio"] > 0.5 else "right"
        confidence = max(dist["left_ratio"], dist["right_ratio"])
        
        return prediction, confidence
    
    def get_context_string(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> str:
        """
        Get a formatted context string from retrieved examples.
        
        Useful for prompt-based models or logging.
        """
        results = self.retrieve(question, top_k)
        
        if not results:
            return "No similar examples found."
        
        lines = ["Similar spatial scenarios:"]
        for i, r in enumerate(results, 1):
            lines.append(
                f"  {i}. Q: {r['question'][:100]}... "
                f"→ A: {r['answer']} (similarity: {r['similarity']:.3f})"
            )
        
        return "\n".join(lines)
