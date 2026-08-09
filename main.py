"""
Self-Learning Spatial Reasoning Agent - Main Entry Point.

CLI interface for training, evaluating, predicting, and running
the self-learning loop with Kadane's algorithm streak detection.

Usage:
    python main.py train [--max-samples N]
    python main.py evaluate
    python main.py predict --question "..."
    python main.py self-learn --episodes N
    python main.py demo-kadanes
"""

import argparse
import os
import sys
import random

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.processor import load_dataset, split_dataset, dataset_stats
from models.base_model import SpatialReasoningModel
from self_learning.kadanes import find_worst_streak
from self_learning.performance_tracker import PerformanceTracker


CSV_PATH = os.path.join(PROJECT_ROOT, "sims_vsi_spatial_data.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")
CHROMA_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
HISTORY_FILE = os.path.join(PROJECT_ROOT, "performance_history.json")


def cmd_train(args):
    """Train the base model."""
    print("=" * 60)
    print("  TRAINING SPATIAL REASONING MODEL")
    print("=" * 60)
    
    # Load data
    max_samples = args.max_samples
    print(f"\nLoading dataset (max_samples={max_samples})...")
    samples = load_dataset(CSV_PATH, max_samples=max_samples)
    
    stats = dataset_stats(samples)
    print(f"\nDataset Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    
    # Split
    train, val, test = split_dataset(samples)
    print(f"\nSplits: train={len(train)}, val={len(val)}, test={len(test)}")
    
    # Train model
    model = SpatialReasoningModel(
        encoder_model=args.encoder,
        classifier_type=args.classifier,
    )
    metrics = model.train(train, val_samples=val)
    
    print(f"\nTraining Metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    
    # Test evaluation
    test_metrics = model.evaluate(test)
    print(f"\nTest Metrics:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Samples: {test_metrics['samples']}")
    
    # Save model
    model.save(MODEL_DIR)
    print(f"\nModel saved to {MODEL_DIR}")
    
    # Optionally set up RAG
    if args.setup_rag:
        print("\nSetting up RAG vector store...")
        from rag.vector_store import SpatialVectorStore
        store = SpatialVectorStore(persist_directory=CHROMA_DIR)
        store.add_samples(train)
        print(f"RAG store populated with {store.count()} samples")


def cmd_evaluate(args):
    """Evaluate the trained model."""
    print("=" * 60)
    print("  EVALUATING MODEL")
    print("=" * 60)
    
    # Load model
    model = SpatialReasoningModel()
    model.load(MODEL_DIR)
    
    # Load test data
    samples = load_dataset(CSV_PATH, max_samples=args.max_samples or 10000)
    _, _, test = split_dataset(samples)
    
    # Base model evaluation
    base_metrics = model.evaluate(test)
    print(f"\nBase Model Metrics:")
    print(f"  Accuracy: {base_metrics['accuracy']:.4f}")
    
    # RAG model evaluation
    if args.use_rag:
        from rag.vector_store import SpatialVectorStore
        from rag.retriever import SpatialRetriever
        from models.rag_model import RAGSpatialModel
        
        store = SpatialVectorStore(persist_directory=CHROMA_DIR)
        retriever = SpatialRetriever(store, top_k=5)
        rag_model = RAGSpatialModel(model, retriever)
        
        # Evaluate on a subset (RAG is slower per-sample)
        eval_subset = test[:min(500, len(test))]
        rag_metrics = rag_model.evaluate(eval_subset)
        
        print(f"\nRAG-Enhanced Metrics:")
        print(f"  Base Accuracy: {rag_metrics['base_accuracy']:.4f}")
        print(f"  RAG Accuracy:  {rag_metrics['rag_accuracy']:.4f}")
        print(f"  Improvement:   {rag_metrics['improvement']:+.4f}")
        print(f"  Agreement:     {rag_metrics['agreement_rate']:.4f}")


def cmd_predict(args):
    """Make a single prediction."""
    model = SpatialReasoningModel()
    model.load(MODEL_DIR)
    
    question = args.question
    prediction, confidence = model.predict(question)
    
    print(f"\nQuestion:   {question}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.4f}")
    
    if args.use_rag:
        from rag.vector_store import SpatialVectorStore
        from rag.retriever import SpatialRetriever
        from models.rag_model import RAGSpatialModel
        
        store = SpatialVectorStore(persist_directory=CHROMA_DIR)
        retriever = SpatialRetriever(store)
        rag_model = RAGSpatialModel(model, retriever)
        
        pred, conf, details = rag_model.predict(question)
        print(f"\nRAG-Enhanced:")
        print(f"  Prediction: {pred}")
        print(f"  Confidence: {conf:.4f}")
        print(f"  Details: {details}")


def cmd_self_learn(args):
    """Run the self-learning loop with Kadane's algorithm."""
    print("=" * 60)
    print("  SELF-LEARNING LOOP WITH KADANE'S ALGORITHM")
    print("=" * 60)
    
    # Load model
    model = SpatialReasoningModel()
    model.load(MODEL_DIR)
    
    # Load fresh test data (simulating incoming questions)
    samples = load_dataset(CSV_PATH, max_samples=args.max_samples or 5000)
    _, val, test = split_dataset(samples)
    
    # Hold back validation samples for checkpoint gating
    validation_samples = val
    print(f"\nHeld-out validation samples: {len(validation_samples)}")
    
    # Shuffle test to simulate random incoming questions
    random.seed(42)
    random.shuffle(test)
    episodes = min(args.episodes, len(test))
    
    # Set up tracker with cooldown and plateau detection
    tracker = PerformanceTracker(
        window_size=args.window_size,
        threshold=args.threshold,
        history_file=HISTORY_FILE,
        cooldown_episodes=args.cooldown,
        plateau_patience=args.plateau_patience,
    )
    
    # Optional RAG setup
    retriever = None
    if args.use_rag:
        from rag.vector_store import SpatialVectorStore
        from rag.retriever import SpatialRetriever
        store = SpatialVectorStore(persist_directory=CHROMA_DIR)
        retriever = SpatialRetriever(store)
    
    # Self-learning retrainer
    from self_learning.retrainer import SelfLearningRetrainer
    if retriever:
        retrainer = SelfLearningRetrainer(
            model=model,
            retriever=retriever,
            tracker=tracker,
            model_dir=MODEL_DIR,
            validation_samples=validation_samples,
        )
    else:
        retrainer = None
    
    print(f"\nRunning {episodes} episodes...")
    print(f"Window size: {args.window_size}")
    print(f"Retrain threshold: {args.threshold}")
    print(f"Cooldown episodes: {args.cooldown}")
    print(f"Plateau patience: {args.plateau_patience}\n")
    
    BATCH_SIZE = 16
    plateau_stopped = False
    
    for batch_start in range(0, episodes, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, episodes)
        batch_samples = test[batch_start:batch_end]
        
        # Batch prediction for encoding efficiency
        batch_questions = [s.question for s in batch_samples]
        batch_results = model.predict_batch(batch_questions)
        
        for j, (sample, (prediction, confidence)) in enumerate(
            zip(batch_samples, batch_results)
        ):
            i = batch_start + j  # global episode index
            
            # Record outcome
            tracker.record_prediction(
                question=sample.question,
                predicted=prediction,
                actual=sample.answer,
                confidence=confidence,
            )
            
            # Check for retraining
            if retrainer:
                result = retrainer.check_and_retrain()
                if result:
                    status = result.get("status")
                    if status == "needs_more_data":
                        print(
                            f"\n🚩 Plateau reached at episode {i+1}. "
                            f"Accuracy is {retrainer._best_accuracy:.2%}. "
                            f"More diverse training data needed to improve further."
                        )
                        plateau_stopped = True
                        break
                    elif status == "cooldown":
                        pass  # silently skip, tracker handles it
                    else:
                        print(f"\n  Episode {i+1}: Retraining triggered!")
            
            # Periodic status
            if (i + 1) % 50 == 0:
                streak = tracker.get_worst_streak()
                snapshot = tracker.get_snapshot()
                cooldown_str = (
                    f"CD:{tracker._episodes_since_retrain}/{tracker.cooldown_episodes}"
                )
                best_str = (
                    f"Best:{retrainer._best_accuracy:.3f}"
                    if retrainer else ""
                )
                print(
                    f"  Episode {i+1}/{episodes} | "
                    f"Acc: {snapshot.accuracy:.3f} | "
                    f"MovAvg: {snapshot.moving_avg_accuracy:.3f} | "
                    f"Worst Streak: {streak.worst_sum} ({streak.severity}) | "
                    f"{cooldown_str} | {best_str}"
                )
        
        if plateau_stopped:
            break
    
    # Final summary
    print("\n" + tracker.summary())
    
    if retrainer:
        print("\n" + retrainer.get_retrain_summary())
        if not plateau_stopped:
            # Final save for persistence
            model.save(MODEL_DIR)
            print(f"\nFinal model state saved to {MODEL_DIR}")
        else:
            print(
                f"\n📊 Model NOT saved again (plateau). "
                f"Best checkpoint is already on disk at {MODEL_DIR}"
            )


def cmd_demo_kadanes(args):
    """Demo Kadane's algorithm with example scores."""
    print("=" * 60)
    print("  KADANE'S ALGORITHM DEMO")
    print("=" * 60)
    
    from self_learning.kadanes import find_worst_streak, find_all_bad_streaks
    
    test_cases = [
        ("All correct", [1, 1, 1, 1, 1]),
        ("All wrong", [-1, -1, -1, -1, -1]),
        ("Streak in middle", [1, 1, -1, -1, -1, 1, 1]),
        ("Streak at end", [1, 1, 1, -1, -1, -1, -1]),
        ("Alternating", [1, -1, 1, -1, 1, -1, 1]),
        ("Recovery after bad", [1, -1, -1, -1, -1, 1, 1, 1, 1, 1]),
        ("Two bad streaks", [-1, -1, 1, 1, -1, -1, -1, 1, -1, -1]),
        (
            "Realistic scenario",
            [1, 1, 1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1, -1, 1],
        ),
    ]
    
    for name, scores in test_cases:
        result = find_worst_streak(scores)
        print(f"\n{name}:")
        print(f"  Scores:   {scores}")
        print(f"  Worst:    {result.worst_sum} "
              f"(indices {result.start_idx}-{result.end_idx})")
        print(f"  Severity: {result.severity}")
        print(f"  Retrain?  {result.needs_retraining}")
    
    # Multi-streak demo
    print("\n\n--- Multi-Streak Detection ---")
    long_scores = [
        1, 1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
        1, 1, -1, 1, 1, 1, -1, -1, -1, 1, 1
    ]
    print(f"\nScores: {long_scores}")
    streaks = find_all_bad_streaks(long_scores, threshold=-3)
    for i, s in enumerate(streaks, 1):
        print(f"  Streak {i}: sum={s.worst_sum}, "
              f"range=[{s.start_idx}:{s.end_idx}], "
              f"severity={s.severity}")


def main():
    parser = argparse.ArgumentParser(
        description="Self-Learning Spatial Reasoning Agent"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument(
        "--max-samples", type=int, default=10000,
        help="Max samples to load (default: 10000)"
    )
    train_parser.add_argument(
        "--encoder", default="all-MiniLM-L6-v2",
        help="Sentence transformer model name"
    )
    train_parser.add_argument(
        "--classifier", default="mlp",
        choices=["mlp", "logistic"],
        help="Classifier type"
    )
    train_parser.add_argument(
        "--setup-rag", action="store_true",
        help="Also set up RAG vector store"
    )
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the model")
    eval_parser.add_argument("--max-samples", type=int, default=10000)
    eval_parser.add_argument("--use-rag", action="store_true")
    
    # Predict command
    pred_parser = subparsers.add_parser("predict", help="Make a prediction")
    pred_parser.add_argument("--question", required=True)
    pred_parser.add_argument("--use-rag", action="store_true")
    
    # Self-learn command
    sl_parser = subparsers.add_parser(
        "self-learn", help="Run self-learning loop"
    )
    sl_parser.add_argument("--episodes", type=int, default=100)
    sl_parser.add_argument("--max-samples", type=int, default=5000)
    sl_parser.add_argument("--window-size", type=int, default=200)
    sl_parser.add_argument("--threshold", type=int, default=-5)
    sl_parser.add_argument("--use-rag", action="store_true")
    sl_parser.add_argument(
        "--cooldown", type=int, default=20,
        help="Episodes to wait between retraining attempts (default: 20)"
    )
    sl_parser.add_argument(
        "--plateau-patience", type=int, default=5,
        help="Consecutive no-improvement retrains before declaring plateau (default: 5)"
    )
    
    # Demo Kadane's
    subparsers.add_parser("demo-kadanes", help="Demo Kadane's algorithm")
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    commands = {
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "predict": cmd_predict,
        "self-learn": cmd_self_learn,
        "demo-kadanes": cmd_demo_kadanes,
    }
    
    commands[args.command](args)


if __name__ == "__main__":
    main()
