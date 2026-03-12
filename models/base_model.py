"""
Base ML Model for Spatial Reasoning.

Uses sentence-transformers to encode spatial questions and trains
a classifier (Logistic Regression or MLP) for left/right prediction.
"""

import os
import pickle
import numpy as np
from typing import Optional

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import joblib

from data.processor import SpatialSample


# Label mapping
LABEL_MAP = {"left": 0, "right": 1}
INV_LABEL_MAP = {0: "left", 1: "right"}


class SpatialReasoningModel:
    """
    ML model for spatial direction prediction (left/right).
    
    Architecture:
    1. Sentence Transformer encodes the question text into a dense vector
    2. A classifier (LogReg or MLP) predicts left/right from the embedding
    
    The model supports:
    - Training from SpatialSample data
    - Prediction with confidence scores
    - Incremental fine-tuning for self-learning
    - Save/load for persistence
    """
    
    def __init__(
        self,
        encoder_model: str = "all-MiniLM-L6-v2",
        classifier_type: str = "mlp",  # 'logistic' or 'mlp'
        random_state: int = 42,
    ):
        self.encoder_model_name = encoder_model
        self.classifier_type = classifier_type
        self.random_state = random_state
        
        # Lazy load the encoder (heavy model)
        self._encoder = None
        self._classifier = None
        self._is_trained = False
    
    @property
    def encoder(self):
        """Lazy-load the sentence transformer encoder."""
        if self._encoder is None:
            if SentenceTransformer is None:
                raise ImportError(
                    "sentence-transformers is required. "
                    "Install with: pip install sentence-transformers"
                )
            print(f"Loading encoder: {self.encoder_model_name}...")
            self._encoder = SentenceTransformer(self.encoder_model_name)
        return self._encoder
    
    def _create_classifier(self):
        """Create a fresh classifier instance."""
        if self.classifier_type == "logistic":
            return LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                C=1.0,
                solver="lbfgs",
            )
        elif self.classifier_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=500,
                random_state=self.random_state,
                early_stopping=False,
                validation_fraction=0.1,
                learning_rate="adaptive",
                learning_rate_init=0.001,
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
    
    def _encode_questions(self, questions: list[str]) -> np.ndarray:
        """Encode a list of questions into embeddings."""
        return self.encoder.encode(
            questions,
            show_progress_bar=len(questions) > 100,
            batch_size=64,
        )
    
    def train(
        self,
        samples: list[SpatialSample],
        val_samples: Optional[list[SpatialSample]] = None,
    ) -> dict:
        """
        Train the model on spatial reasoning samples.
        
        Args:
            samples: Training samples
            val_samples: Optional validation samples for evaluation
        
        Returns:
            Dictionary with training metrics
        """
        print(f"Training on {len(samples)} samples...")
        
        # Prepare data
        questions = [s.question for s in samples]
        labels = np.array([LABEL_MAP[s.answer] for s in samples])
        
        # Encode questions
        print("Encoding training questions...")
        X_train = self._encode_questions(questions)
        
        # Create and train classifier
        self._classifier = self._create_classifier()
        print(f"Training {self.classifier_type} classifier...")
        self._classifier.fit(X_train, labels)
        self._is_trained = True
        
        # Training metrics
        train_pred = self._classifier.predict(X_train)
        train_acc = accuracy_score(labels, train_pred)
        
        metrics = {
            "train_accuracy": train_acc,
            "train_samples": len(samples),
            "embedding_dim": X_train.shape[1],
        }
        
        # Validation metrics
        if val_samples:
            val_metrics = self.evaluate(val_samples)
            metrics.update({
                f"val_{k}": v for k, v in val_metrics.items()
            })
        
        print(f"Training complete. Train accuracy: {train_acc:.4f}")
        return metrics
    
    def predict(self, question: str) -> tuple[str, float]:
        """
        Predict direction for a single question.
        
        Args:
            question: The spatial reasoning question
        
        Returns:
            Tuple of (prediction, confidence)
            prediction: 'left' or 'right'
            confidence: probability of the predicted class (0-1)
        """
        if not self._is_trained:
            raise RuntimeError("Model is not trained yet. Call train() first.")
        
        embedding = self._encode_questions([question])
        
        pred_label = self._classifier.predict(embedding)[0]
        
        # Get probability for confidence
        try:
            proba = self._classifier.predict_proba(embedding)[0]
            confidence = max(proba)
        except AttributeError:
            confidence = 0.5
        
        return INV_LABEL_MAP[pred_label], confidence
    
    def predict_batch(
        self, questions: list[str]
    ) -> list[tuple[str, float]]:
        """
        Predict directions for a batch of questions.
        
        Returns list of (prediction, confidence) tuples.
        """
        if not self._is_trained:
            raise RuntimeError("Model is not trained yet.")
        
        embeddings = self._encode_questions(questions)
        pred_labels = self._classifier.predict(embeddings)
        
        try:
            probas = self._classifier.predict_proba(embeddings)
            confidences = [max(p) for p in probas]
        except AttributeError:
            confidences = [0.5] * len(questions)
        
        return [
            (INV_LABEL_MAP[label], conf)
            for label, conf in zip(pred_labels, confidences)
        ]
    
    def evaluate(self, samples: list[SpatialSample]) -> dict:
        """
        Evaluate the model on a set of samples.
        
        Returns dictionary with accuracy, classification report, etc.
        """
        if not self._is_trained:
            raise RuntimeError("Model is not trained yet.")
        
        questions = [s.question for s in samples]
        true_labels = np.array([LABEL_MAP[s.answer] for s in samples])
        
        embeddings = self._encode_questions(questions)
        pred_labels = self._classifier.predict(embeddings)
        
        acc = accuracy_score(true_labels, pred_labels)
        cm = confusion_matrix(true_labels, pred_labels)
        report = classification_report(
            true_labels, pred_labels,
            target_names=["left", "right"],
            output_dict=True,
        )
        
        return {
            "accuracy": acc,
            "samples": len(samples),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }
    
    def fine_tune(
        self,
        new_samples: list[SpatialSample],
        learning_rate: float = 0.0005,
    ) -> dict:
        """
        Fine-tune the model on new samples (for self-learning).
        
        This does partial_fit for supported classifiers or retrains
        with a smaller learning rate.
        
        Args:
            new_samples: New samples to learn from
            learning_rate: Learning rate for fine-tuning
        
        Returns:
            Dictionary with fine-tuning metrics
        """
        if not self._is_trained:
            raise RuntimeError("Model is not trained yet.")
        
        questions = [s.question for s in new_samples]
        labels = np.array([LABEL_MAP[s.answer] for s in new_samples])
        
        embeddings = self._encode_questions(questions)
        
        if self.classifier_type == "mlp":
            # MLP supports partial_fit for incremental learning
            self._classifier.learning_rate_init = learning_rate
            self._classifier.partial_fit(embeddings, labels)
        else:
            # For LogReg, warm_start with reduced C for regularization
            self._classifier.set_params(warm_start=True, C=0.5)
            self._classifier.fit(embeddings, labels)
        
        # Evaluate on fine-tuning data
        pred = self._classifier.predict(embeddings)
        acc = accuracy_score(labels, pred)
        
        return {
            "fine_tune_accuracy": acc,
            "fine_tune_samples": len(new_samples),
        }
    
    def save(self, directory: str):
        """Save model to disk."""
        os.makedirs(directory, exist_ok=True)
        
        # Save classifier
        classifier_path = os.path.join(directory, "classifier.joblib")
        joblib.dump(self._classifier, classifier_path)
        
        # Save metadata
        meta = {
            "encoder_model": self.encoder_model_name,
            "classifier_type": self.classifier_type,
            "is_trained": self._is_trained,
        }
        meta_path = os.path.join(directory, "model_meta.json")
        import json
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        
        print(f"Model saved to {directory}")
    
    def load(self, directory: str):
        """Load model from disk."""
        import json
        
        # Load metadata
        meta_path = os.path.join(directory, "model_meta.json")
        with open(meta_path, "r") as f:
            meta = json.load(f)
        
        self.encoder_model_name = meta["encoder_model"]
        self.classifier_type = meta["classifier_type"]
        self._is_trained = meta["is_trained"]
        
        # Load classifier
        classifier_path = os.path.join(directory, "classifier.joblib")
        self._classifier = joblib.load(classifier_path)
        
        print(f"Model loaded from {directory}")
    
    @property
    def is_trained(self) -> bool:
        return self._is_trained
