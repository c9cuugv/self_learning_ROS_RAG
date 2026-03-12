"""
Quick Prediction Script — Load trained model and answer questions instantly.

Usage:
    # Single question:
    python predict.py "If I am standing by the fridge and facing the sofa, is the tv to the left or the right?"

    # Interactive mode (keep asking questions):
    python predict.py --interactive

    # With RAG enhancement:
    python predict.py --rag "If I am standing by the bed and facing the door, is the lamp to the left or right?"
"""

import os
import sys
import argparse
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")
CHROMA_DIR = os.path.join(PROJECT_ROOT, "chroma_db")

# Global model instance — loaded ONCE, reused for every prediction
_model = None
_rag_model = None


def get_model():
    """Load model once and cache it globally."""
    global _model
    if _model is None:
        from models.base_model import SpatialReasoningModel
        _model = SpatialReasoningModel()
        
        if not os.path.exists(os.path.join(MODEL_DIR, "classifier.joblib")):
            print("No trained model found!")
            print("   Train first with: python main.py train --max-samples 5000")
            sys.exit(1)
        
        print("Loading model (one-time)...")
        start = time.time()
        _model.load(MODEL_DIR)
        print(f"Model loaded in {time.time() - start:.2f}s\n")
    
    return _model


def get_rag_model():
    """Load RAG-enhanced model once and cache it globally."""
    global _rag_model
    if _rag_model is None:
        from rag.vector_store import SpatialVectorStore
        from rag.retriever import SpatialRetriever
        from models.rag_model import RAGSpatialModel
        
        model = get_model()
        
        if not os.path.exists(CHROMA_DIR):
            print("No RAG store found. Using base model only.")
            print("   Set up RAG with: python main.py train --setup-rag")
            return None
        
        print("Loading RAG store...")
        store = SpatialVectorStore(persist_directory=CHROMA_DIR)
        retriever = SpatialRetriever(store, top_k=5)
        _rag_model = RAGSpatialModel(model, retriever)
        print(f"RAG loaded ({store.count()} entries)\n")
    
    return _rag_model


def predict_single(question: str, use_rag: bool = False) -> dict:
    """
    Predict answer for a single question.
    
    This is the function you can import and call from anywhere:
        from predict import predict_single
        result = predict_single("If I am standing by the fridge...")
    
    Returns:
        dict with 'answer', 'confidence', and optional 'details'
    """
    if use_rag:
        rag_model = get_rag_model()
        if rag_model:
            pred, conf, details = rag_model.predict(question)
            return {
                "answer": pred,
                "confidence": conf,
                "method": "rag_ensemble",
                "details": details,
            }
    
    model = get_model()
    pred, conf = model.predict(question)
    return {
        "answer": pred,
        "confidence": conf,
        "method": "base_model",
    }


def interactive_mode(use_rag: bool = False):
    """Interactive Q&A loop — model stays loaded in memory."""
    print("=" * 55)
    print("Spatial Reasoning Agent — Interactive Mode")
    print("=" * 55)
    print("Ask spatial questions. Type 'quit' to exit.\n")
    
    # Pre-load model once
    if use_rag:
        get_rag_model()
    else:
        get_model()
    
    while True:
        try:
            question = input("Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        start = time.time()
        result = predict_single(question, use_rag=use_rag)
        elapsed = time.time() - start
        
        print(f"Answer:     {result['answer'].upper()}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"Time:       {elapsed*1000:.0f}ms")
        
        if "details" in result:
            d = result["details"]
            if not d.get("agreement", True):
                print(f"Base said '{d['base_prediction']}', "
                      f"RAG said '{d['rag_prediction']}'")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Predict spatial directions using trained model"
    )
    parser.add_argument(
        "question", nargs="?", default=None,
        help="Spatial question to answer"
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="Interactive mode — keep asking questions"
    )
    parser.add_argument(
        "--rag", action="store_true",
        help="Use RAG-enhanced predictions"
    )
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_mode(use_rag=args.rag)
    elif args.question:
        result = predict_single(args.question, use_rag=args.rag)
        print(f"Answer:     {result['answer']}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"Method:     {result['method']}")
    else:
        parser.print_help()
        print("\n\nExamples:")
        print('  python predict.py "If I am standing by the fridge and facing the sofa, is the tv to the left or right?"')
        print('  python predict.py --interactive')
        print('  python predict.py --rag --interactive')


if __name__ == "__main__":
    main()
