# Self-Learning Spatial Reasoning Agent

A self-learning ML agent that understands spatial relationships between objects using NLP, RAG (Retrieval-Augmented Generation), and **Kadane's algorithm** for intelligent performance streak detection.

## 🧠 What It Does

The agent answers spatial reasoning questions like:
> *"If I am standing by the fridge and facing the sofa, is the TV to the left or the right of the sofa?"*

Trained on **406K spatial Q&A pairs** from simulated environments, it combines:
- **NLP Classification**: Sentence embeddings + MLP classifier
- **RAG Enhancement**: ChromaDB retrieval of similar spatial scenarios
- **Self-Learning**: Kadane's algorithm detects bad performance streaks → triggers retraining
- **REST API**: FastAPI + Supabase for persistent storage and HTTP access

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────┐
│              New Question                             │
│                    │                                  │
│          ┌────────┴────────┐                         │
│          ▼                 ▼                         │
│   ┌─────────────┐  ┌──────────────┐                 │
│   │  Base Model  │  │ RAG Retriever │                 │
│   │ (Embeddings  │  │ (ChromaDB     │                 │
│   │  + MLP)      │  │  Top-K)       │                 │
│   └──────┬──────┘  └──────┬───────┘                 │
│          └────────┬───────┘                          │
│                   ▼                                  │
│         ┌─────────────────┐                          │
│         │ Ensemble Predict │                          │
│         └────────┬────────┘                          │
│                  ▼                                   │
│      ┌───────────────────┐      ┌──────────────┐    │
│      │ Performance Tracker│─────▶│ Supabase DB  │    │
│      │ (Kadane's Algo)    │      │ (PostgreSQL) │    │
│      └─────────┬─────────┘      └──────────────┘    │
│                ▼                                     │
│     Bad Streak? → Self-Retrain                       │
└──────────────────────────────────────────────────────┘
              ▲                          │
              │      FastAPI REST API    │
              └──────────────────────────┘
```

## 🚀 Full Session Guide

### Step 1: Install Dependencies

```bash
# Clone the repo
git clone git@github.com:c9cuugv/self_learning_ROS_RAG.git
cd self_learning_ROS_RAG

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # macOS/Linux

# Install all dependencies
pip install -r requirements.txt
```

### Step 2: Configure Supabase

Create a `.env` file in the project root with your Supabase credentials:

```bash
# .env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your-anon-key-here
```

> **Note:** The `.env` file is gitignored and will not be committed.

### Step 3: Train the Model

```bash
# Train with a small sample for quick testing
python main.py train --max-samples 5000 --setup-rag

# Or train with more data for better accuracy
python main.py train --max-samples 50000 --setup-rag
```

### Step 4: Start the API Server

```bash
# Start the FastAPI server
uvicorn api:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### Step 5: Use the System

You can interact via **CLI** or **API**:

#### CLI Usage

```bash
# Make a single prediction
python main.py predict --question "If I am standing by the bed and facing the door, is the lamp to the left or the right of the door?"

# Run self-learning loop (200 episodes)
python main.py self-learn --episodes 200 --use-rag

# Evaluate model accuracy
python main.py evaluate --use-rag

# Demo Kadane's algorithm
python main.py demo-kadanes
```

#### API Usage (while server is running)

```bash
# Health check
curl http://localhost:8000/api/health

# Log a prediction
curl -X POST http://localhost:8000/api/predictions \
  -H "Content-Type: application/json" \
  -d '{
    "question": "If I am standing by the fridge and facing the sofa, is the TV to the left or the right?",
    "predicted": "left",
    "actual": "right",
    "confidence": 0.72
  }'

# Get all predictions (paginated)
curl "http://localhost:8000/api/predictions?limit=50&offset=0"

# Get prediction statistics
curl http://localhost:8000/api/predictions/stats

# Save a performance snapshot
curl -X POST http://localhost:8000/api/performance \
  -H "Content-Type: application/json" \
  -d '{
    "total_predictions": 100,
    "correct_predictions": 85,
    "accuracy": 0.85,
    "cumulative_score": 70,
    "moving_avg_accuracy": 0.88,
    "worst_streak_sum": -3,
    "worst_streak_severity": "warning",
    "needs_retraining": false
  }'

# Get latest performance snapshot
curl http://localhost:8000/api/performance

# Log a training run
curl -X POST http://localhost:8000/api/training-runs \
  -H "Content-Type: application/json" \
  -d '{
    "severity": "critical",
    "streak_sum": -7,
    "streak_length": 8,
    "misclassified_count": 12,
    "finetune_samples": 45,
    "learning_rate": 0.001,
    "metrics": {"accuracy": 0.91}
  }'

# List training runs
curl http://localhost:8000/api/training-runs
```

### Step 6: Stop the Session

```bash
# Stop the API server
# Press Ctrl+C in the terminal running uvicorn

# Deactivate virtual environment
deactivate
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/predictions` | Log a new prediction |
| `GET` | `/api/predictions` | List predictions (paginated) |
| `GET` | `/api/predictions/stats` | Aggregate statistics |
| `POST` | `/api/performance` | Save performance snapshot |
| `GET` | `/api/performance` | Get latest snapshot |
| `POST` | `/api/training-runs` | Log a training run |
| `GET` | `/api/training-runs` | List training runs |

## 📁 Project Structure

```
├── api/
│   ├── __init__.py            # FastAPI app with CORS middleware
│   ├── config.py              # Supabase env config loader
│   ├── supabase_client.py     # Supabase CRUD helpers
│   └── routes.py              # REST API endpoints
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
├── .env                       # Supabase credentials (gitignored)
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
