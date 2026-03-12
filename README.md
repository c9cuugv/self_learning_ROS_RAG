# Self-Learning Spatial Reasoning Agent

A self-learning ML agent that understands spatial relationships between objects using NLP, RAG (Retrieval-Augmented Generation), and **Kadane's algorithm** for intelligent performance streak detection.

## 🧠 What It Does

The agent answers spatial reasoning questions like:
> *"If I am standing by the fridge and facing the sofa, is the TV to the left or the right of the sofa?"*

Trained on **406K spatial Q&A pairs** from simulated environments, it combines:
- **NLP Classification**: Sentence embeddings + MLP classifier
- **RAG Enhancement**: ChromaDB retrieval of similar spatial scenarios
- **Self-Learning**: Kadane's algorithm detects bad performance streaks → triggers retraining

## 🏗️ Architecture

```
┌─────────────────────────────────────────────┐
│              New Question                    │
│                    │                         │
│          ┌────────┴────────┐                │
│          ▼                 ▼                │
│   ┌─────────────┐  ┌──────────────┐        │
│   │  Base Model  │  │ RAG Retriever │        │
│   │ (Embeddings  │  │ (ChromaDB     │        │
│   │  + MLP)      │  │  Top-K)       │        │
│   └──────┬──────┘  └──────┬───────┘        │
│          └────────┬───────┘                 │
│                   ▼                         │
│         ┌─────────────────┐                 │
│         │ Ensemble Predict │                 │
│         └────────┬────────┘                 │
│                  ▼                          │
│      ┌───────────────────┐                  │
│      │ Performance Tracker │                 │
│      │ (Kadane's Algo)     │                 │
│      └─────────┬─────────┘                  │
│                ▼                            │
│     Bad Streak? → Self-Retrain              │
└─────────────────────────────────────────────┘
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Demo Kadane's algorithm
python main.py demo-kadanes

# Train the model (use --max-samples for faster testing)
python main.py train --max-samples 5000 --setup-rag

# Evaluate
python main.py evaluate --use-rag

# Predict
python main.py predict --question "If I am standing by the bed and facing the door, is the lamp to the left or the right of the door?"

# Run self-learning loop
python main.py self-learn --episodes 200 --use-rag
```

## 📁 Project Structure

```
├── data/
│   └── processor.py           # CSV parser, feature extraction
├── models/
│   ├── base_model.py          # Sentence-transformer + MLP classifier
│   └── rag_model.py           # RAG-enhanced ensemble model
├── rag/
│   ├── vector_store.py        # ChromaDB integration
│   └── retriever.py           # Similarity search retriever
├── self_learning/
│   ├── kadanes.py             # ⭐ Kadane's algorithm for streak detection
│   ├── performance_tracker.py # Rolling performance window
│   └── retrainer.py           # Adaptive self-retraining
├── tests/
│   ├── test_kadanes.py
│   ├── test_processor.py
│   └── test_self_learning.py
├── main.py                    # CLI entry point
├── requirements.txt
└── sims_vsi_spatial_data.csv  # 406K training samples
```

## ⭐ Kadane's Algorithm for Self-Learning

The core innovation: using **Kadane's algorithm** to detect when the model is consistently failing.

### How it works:
1. Each prediction gets scored: ✅ correct = **+1**, ❌ wrong = **-1**
2. Kadane's algorithm finds the **worst contiguous subsequence** in O(n)
3. The severity determines the response:

| Worst Sum | Severity | Action |
|-----------|----------|--------|
| ≥ 0       | Healthy  | Continue |
| -1 to -2  | Minor    | Monitor |
| -3 to -4  | Warning  | Alert |
| -5 to -9  | Critical | **Retrain** |
| ≤ -10     | Severe   | **Aggressive Retrain** |

### Example:
```
Predictions: ✅ ✅ ❌ ❌ ❌ ❌ ❌ ✅ ✅ ✅
Scores:      +1 +1 -1 -1 -1 -1 -1 +1 +1 +1
                  └──── worst streak ────┘
                  Kadane's finds: sum = -5 (Critical!)
                  → Triggers retraining
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_kadanes.py -v
```

## 📊 Data

The dataset contains **406,098** spatial reasoning Q&A pairs from simulated indoor environments:
- **Questions**: Relative spatial direction queries (left/right)
- **Objects**: 100+ unique household objects (fridge, sofa, bed, counter, etc.)
- **Format**: `"If I am standing by {A} and facing {B}, is {C} to the left or right of {B}?"`
# self_learning_ROS_RAG
