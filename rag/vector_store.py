"""
RAG Vector Store using ChromaDB.

Stores spatial Q&A pairs as embeddings in ChromaDB for retrieval-augmented
predictions. When the model encounters a new question, it retrieves
similar past questions to inform its prediction.
"""

import os
from typing import Optional

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None

from data.processor import SpatialSample


class SpatialVectorStore:
    """
    ChromaDB-based vector store for spatial reasoning Q&A pairs.
    
    Stores questions as documents with their answers and spatial features
    as metadata. Supports similarity search for RAG retrieval.
    """
    
    COLLECTION_NAME = "spatial_qa"
    
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        if chromadb is None:
            raise ImportError(
                "chromadb is required. Install with: pip install chromadb"
            )
        
        self.persist_directory = persist_directory
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Use ChromaDB's built-in sentence-transformer embedding
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    
    def add_samples(
        self,
        samples: list[SpatialSample],
        batch_size: int = 500,
    ) -> int:
        """
        Add spatial Q&A samples to the vector store.
        
        Args:
            samples: List of SpatialSample objects
            batch_size: Number of samples to add per batch
        
        Returns:
            Number of samples added
        """
        total_added = 0
        
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            
            ids = [s.id for s in batch]
            documents = [s.question for s in batch]
            metadatas = [
                {
                    "answer": s.answer,
                    "observer_object": s.observer_object,
                    "facing_object": s.facing_object,
                    "target_object": s.target_object,
                    "question_type": s.question_type,
                }
                for s in batch
            ]
            
            # Upsert to handle duplicates
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
            
            total_added += len(batch)
            if total_added % 5000 == 0:
                print(f"  Added {total_added}/{len(samples)} samples...")
        
        print(f"Total samples in store: {self.collection.count()}")
        return total_added
    
    def query(
        self,
        question: str,
        n_results: int = 5,
        min_similarity: float = 0.3,
    ) -> list[dict]:
        """
        Query the vector store for similar spatial questions.
        
        Args:
            question: The spatial question to search for
            n_results: Number of results to return
            min_similarity: Minimum cosine similarity threshold
        
        Returns:
            List of dicts with keys: question, answer, similarity, metadata
        """
        results = self.collection.query(
            query_texts=[question],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        
        matched = []
        if results and results["documents"]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # ChromaDB returns distance, convert to similarity
                similarity = 1 - dist
                
                if similarity >= min_similarity:
                    matched.append({
                        "question": doc,
                        "answer": meta["answer"],
                        "similarity": similarity,
                        "observer_object": meta.get("observer_object", ""),
                        "facing_object": meta.get("facing_object", ""),
                        "target_object": meta.get("target_object", ""),
                    })
        
        return matched
    
    def count(self) -> int:
        """Get total number of documents in the store."""
        return self.collection.count()
    
    def clear(self):
        """Clear all documents from the store."""
        self.client.delete_collection(self.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    
    def get_answer_distribution(
        self,
        question: str,
        n_results: int = 10,
    ) -> dict:
        """
        Get the answer distribution from similar questions.
        
        Returns dict with 'left' and 'right' counts and ratios.
        """
        results = self.query(question, n_results=n_results)
        
        left_count = sum(1 for r in results if r["answer"] == "left")
        right_count = sum(1 for r in results if r["answer"] == "right")
        total = left_count + right_count
        
        return {
            "left_count": left_count,
            "right_count": right_count,
            "left_ratio": left_count / total if total > 0 else 0.5,
            "right_ratio": right_count / total if total > 0 else 0.5,
            "total_retrieved": total,
            "confidence": abs(left_count - right_count) / total if total > 0 else 0,
        }
