---
name: autoresearch
description: >
  Run autonomous ML experimentation on the Self-Learning Spatial Reasoning Agent. Use this skill
  whenever the user wants to set up or run autoresearch, do autonomous overnight experiments,
  iterate on the model architecture/hyperparameters (base_model.py, rag_model.py), track
  rag_accuracy improvement, or let an AI agent autonomously optimize the spatial reasoning
  pipeline. Also trigger when the user says things like "let's start an autoresearch run",
  "kick off experiments", "run the agent loop", "optimize the model", or "let me leave this
  running overnight". Covers the full lifecycle: setup, baseline, experiment loop, logging,
  and result interpretation.
compatibility: "Requires: Docker, docker compose, Python 3.10+ (on host for code edits). Dataset (sims_vsi_spatial_data.csv) must be present. No GPU required — all training runs inside Docker (8GB RAM container)."
---

# autoresearch Skill — Spatial Reasoning Agent

Guide the agent through autonomous experimentation on the Self-Learning Spatial Reasoning system.

---

## Overview

This system gives an AI agent a real spatial reasoning ML pipeline and lets it experiment
autonomously. The loop: form hypothesis → edit model/RAG code → train → evaluate → keep or
discard → log to `results.tsv` → repeat indefinitely. The human defines the research
direction; the agent iterates on model architecture, hyperparameters, RAG configuration,
and self-learning strategy.

**Primary metric:** `rag_accuracy` (the RAG-enhanced ensemble accuracy on the test set).
Lower is NOT better here — **higher accuracy = better**. Secondary metrics: `base_accuracy`,
`improvement` (rag vs base delta), and `agreement_rate`.

**Key files:**

| File | Role | Editable? |
|------|------|-----------|
| `data/processor.py` | CSV parser, feature extraction, data splits | ❌ Never |
| `self_learning/kadanes.py` | Kadane's algorithm for streak detection | ❌ Never |
| `self_learning/performance_tracker.py` | Rolling performance window | ❌ Never |
| `models/base_model.py` | Sentence-transformer + MLP/LogReg classifier | ✅ Agent edits |
| `models/rag_model.py` | RAG-enhanced ensemble model | ✅ Agent edits |
| `self_learning/retrainer.py` | Adaptive self-retraining strategy | ✅ Agent edits |
| `rag/vector_store.py` | ChromaDB integration | ⚠️ Careful edits only |
| `rag/retriever.py` | Similarity search retriever | ⚠️ Careful edits only |
| `main.py` | CLI entry point | ⚠️ Only CLI args/wiring |
| `results.tsv` | Experiment log (untracked by git) | Agent writes, human reads |

---

## Phase 1: Setup

Before the loop can begin, complete this checklist with the user:

1. **Agree on a run tag** — propose a date-based tag (e.g. `mar19`). Confirm the branch
   `autoresearch/<tag>` does not already exist.

2. **Create the branch:**
   ```bash
   git checkout -b autoresearch/<tag>
   ```

3. **Read all in-scope files** for context — do this before proposing any changes:
   ```bash
   cat README.md
   cat models/base_model.py
   cat models/rag_model.py
   cat self_learning/retrainer.py
   cat rag/retriever.py
   cat rag/vector_store.py
   cat main.py
   ```

4. **Verify data exists and Docker image is built:**
   ```bash
   ls -lh sims_vsi_spatial_data.csv   # Should be ~110MB, 406K rows
   ls saved_models/                    # Should contain classifier.joblib + model_meta.json
   ls chroma_db/                       # Should contain ChromaDB files
   docker compose -f docker-compose.train.yml build   # Build/rebuild Docker image
   ```
   If `saved_models/` is empty, tell the user:
   > "No trained model found. Run the Docker trainer first:"
   > `docker compose -f docker-compose.train.yml run --rm trainer train --max-samples 10000 --setup-rag`

5. **Establish baseline** — run evaluation inside Docker and record the starting point:
   ```bash
   docker compose -f docker-compose.train.yml run --rm trainer \
     evaluate --max-samples 10000 --use-rag 2>&1 | tee baseline.log
   ```
   Extract the key metrics:
   ```
   Base Accuracy: X.XXXX
   RAG Accuracy:  X.XXXX
   Improvement:   +X.XXXX
   Agreement:     X.XXXX
   ```

6. **Initialize results.tsv** (if not already present):
   ```
   commit	rag_accuracy	base_accuracy	improvement	description
   ```
   (Tab-separated — NOT comma-separated. Commas break descriptions.)
   
   Add the baseline row:
   ```
   <7-char-hash>	<rag_accuracy>	<base_accuracy>	<improvement>	baseline (<key params>)
   ```

7. **Confirm** setup looks good to the user, then immediately proceed to the loop.

---

## Phase 2: The Experiment Loop

Run this loop **indefinitely** after setup is confirmed. Never stop to ask the user for
permission to continue — they may be asleep.

```
LOOP FOREVER:
  1. Note current git state (branch, HEAD commit)
  2. Form a hypothesis — what change might improve rag_accuracy?
  3. Edit the relevant file(s) on the host (see editable files above)
  4. git commit the change with a descriptive message
  5. Retrain the model (in Docker — saves host RAM):
       docker compose -f docker-compose.train.yml run --rm trainer \
         train --max-samples 10000 --setup-rag 2>&1 | tee run.log
  6. Evaluate (in Docker):
       docker compose -f docker-compose.train.yml run --rm trainer \
         evaluate --max-samples 10000 --use-rag 2>&1 | tee -a run.log
  7. Extract results:
       grep -E "Accuracy|Improvement|Agreement" run.log
  8. Handle outcome (see Decision Rules below)
  9. Log to results.tsv
  10. Repeat
```

> **Note:** Docker mounts the project root at `/app`, so code edits on the host
> are immediately visible inside the container. No rebuild needed between iterations.

### Training Sample Sizes

| Purpose | Command | Time Estimate |
|---------|---------|---------------|
| Quick iteration | `--max-samples 5000` | ~1-2 min |
| Standard run | `--max-samples 10000` | ~3-5 min |
| Thorough validation | `--max-samples 50000` | ~15-20 min |
| Full dataset | `--max-samples 400000` | ~1-2 hours |

**Recommended:** Use `--max-samples 10000` during the experiment loop. If a promising
change is found, validate it with `--max-samples 50000` before finalizing.

### Decision Rules

| Outcome | Action |
|---------|--------|
| `rag_accuracy` improved (higher) | ✅ **Keep** — advance the branch on this commit |
| `rag_accuracy` equal or worse | ❌ **Discard** — `git reset --hard HEAD~1` |
| Run crashed (no accuracy output) | Check `tail -n 50 run.log` for stack trace |
| Simple crash (typo, missing import) | Fix and re-run |
| Fundamental failure (out of memory, broken architecture) | Log as `crash`, discard, move on |
| Training exceeds 15 minutes (at 10K samples) | Kill it, treat as failure, discard |

### Constraints (NEVER violate these)

- **Never edit** `data/processor.py` or `self_learning/kadanes.py` — these are stable infrastructure
- **Never edit** `tests/` — tests must stay passing
- No new pip packages. Use only what's in `requirements.txt`
- Do not change the evaluation harness (the `evaluate` subcommand's core logic)
- Do not change the `SpatialSample` dataclass structure
- After **every** edit, confirm tests still pass:
  ```bash
  docker compose -f docker-compose.train.yml run --rm --entrypoint python trainer \
    -m pytest tests/ -q 2>&1 | tail -5
  ```

### What's fair game to experiment with

**In `models/base_model.py`:**
- Classifier type (MLP vs LogReg vs custom)
- MLP hidden layer sizes (current: `(128, 64)`)
- MLP hyperparameters: `max_iter`, `learning_rate`, `learning_rate_init`, `early_stopping`
- Sentence transformer model (current: `all-MiniLM-L6-v2`)
  - Try: `all-mpnet-base-v2`, `paraphrase-MiniLM-L6-v2`, `multi-qa-MiniLM-L6-cos-v1`
- Embedding preprocessing (normalization, dimensionality reduction)
- Fine-tuning strategy in `fine_tune()` (partial_fit params, warm_start behavior)

**In `models/rag_model.py`:**
- Ensemble weights (current: `base_weight=0.6`, `rag_weight=0.4`)
- Confidence combination strategy
- Disagreement resolution logic
- Confidence boosting formula when base + RAG agree

**In `rag/retriever.py`:**
- `top_k` for retrieval (current: 5)
- Minimum similarity threshold
- RAG voting strategy (majority vs weighted by similarity)

**In `rag/vector_store.py`:**
- Embedding function for ChromaDB
- Distance metric (cosine vs L2 vs IP)
- Collection configuration

**In `self_learning/retrainer.py`:**
- Severity → learning rate mapping
- Severity → RAG_K mapping
- Sample construction strategy for fine-tuning
- Deduplication logic

---

## Phase 3: Logging

After each experiment, append a row to `results.tsv`:

```
<7-char-hash>	<rag_accuracy>	<base_accuracy>	<improvement>	<description>
```

**Columns:**
- `commit` — 7-char git hash (or `[retrain]` for full retrain runs)
- `rag_accuracy` — e.g. `0.9200` (the RAG-ensemble accuracy)
- `base_accuracy` — e.g. `0.9200` (the base model accuracy)
- `improvement` — the delta `rag_accuracy - base_accuracy`, with sign: `+0.0200` or `-0.0100`
- `description` — short description with status prefix

**Description format:**
- Kept: `increase hidden layers to (256, 128) — rag_accuracy 0.84→0.87`
- Discarded: `discard: switch to LogReg — no accuracy gain`
- Crashed: `crash: OOM with all-mpnet-base-v2 encoder`
- Retrain baseline: `new baseline after model retrain — <key change>`

**Example log:**
```
commit	rag_accuracy	base_accuracy	improvement	description
9a59afa	0.8400	0.8400	+0.0000	baseline (base_weight=0.6, rag_weight=0.4, top_k=5)
b7087bb	0.8400	0.8400	+0.0000	discard: min_similarity 0.3→0.5 — no change
c1d2e3f	0.8800	0.8600	+0.0200	increase MLP to (256, 128) — rag_accuracy +0.04
d4e5f6g	0.0000	0.0000	+0.0000	crash: OOM with all-mpnet-base-v2
```

> ⚠️ Do NOT `git add` results.tsv — keep it untracked.

---

## Experiment Strategy Guide

Use this to inform hypotheses. Start conservative, escalate if early wins stall.

### Early experiments (low risk, try first)
- Adjust MLP hidden layers: `(128, 64)` → `(256, 128)` or `(64, 32)`
- Tune `learning_rate_init`: try 0.0005, 0.002, 0.005
- Enable `early_stopping=True` with `validation_fraction=0.15`
- Adjust ensemble weights: try `(0.5, 0.5)`, `(0.7, 0.3)`, `(0.4, 0.6)`
- Change RAG `top_k`: try 3, 7, 10
- Increase `max_iter` to 1000

### Mid experiments (moderate risk)
- Try different sentence-transformer models:
  - `all-mpnet-base-v2` (larger, slower, potentially better)
  - `paraphrase-MiniLM-L6-v2` (paraphrase-optimized)
  - `multi-qa-MiniLM-L6-cos-v1` (Q&A-optimized)
- Switch classifier: MLP → LogReg with different `C` values
- Add L2 normalization to embeddings before classification
- Change the RAG disagreement resolution to use similarity-weighted voting instead of confidence-weighted
- Try different `solver` options for MLP or LogReg

### Bold experiments (higher risk, higher reward)
- Add feature engineering: extract object identity features and concatenate with embeddings
- Try PCA/UMAP dimensionality reduction before classification
- Implement a custom confidence calibration in the ensemble
- Change the self-learning retrainer to use different severity thresholds
- Experiment with the retrain learning rate schedule
- Try a 3-layer MLP: `(256, 128, 64)`
- Add dropout-like behavior by using `alpha` regularization in MLP

### Simplicity criterion
All else being equal, simpler code is better:
- 0.005 accuracy improvement + 30 lines of hacky code → probably skip
- 0.005 improvement from a config change → definitely keep
- No accuracy change but much simpler code → keep
- Same accuracy but faster training → keep

---

## Self-Learning Loop Experiments

After tuning the base model and RAG ensemble, run the self-learning loop to test
how well the model adapts:

```bash
docker compose -f docker-compose.train.yml run --rm trainer \
  self-learn --episodes 200 --use-rag --max-samples 10000 2>&1 | tee self_learn.log
```

Key metrics to extract:
```bash
grep -E "Acc:|MovAvg:|Worst Streak:|Retraining triggered" self_learn.log
```

Interesting experiments for self-learning:
- Adjust `--window-size` (default: 200) — smaller = more sensitive to streaks
- Adjust `--threshold` (default: -5) — less negative = retrain sooner
- Modify retrainer severity-to-LR mapping in `retrainer.py`
- Change the number of RAG examples retrieved per misclassified sample

---

## Reading Output

### After `python main.py train`:
```
Training Metrics:
  train_accuracy: 0.XXXX
  train_samples: NNNNN
  embedding_dim: 384

Test Metrics:
  Accuracy: 0.XXXX
  Samples: NNNN
```

### After `python main.py evaluate --use-rag`:
```
Base Model Metrics:
  Accuracy: 0.XXXX        ← base_accuracy for results.tsv

RAG-Enhanced Metrics:
  Base Accuracy: 0.XXXX
  RAG Accuracy:  0.XXXX   ← primary metric (rag_accuracy)
  Improvement:   +0.XXXX  ← improvement column
  Agreement:     0.XXXX   ← how often base and RAG agree
```

Quick extract:
```bash
grep -E "^  (Base |RAG |Improvement|Agreement)" run.log
```

---

## When the User Returns

If a user returns after an overnight run, help them review results:
```bash
cat results.tsv
git log --oneline autoresearch/<tag>
```

Summarize:
- How many experiments ran
- Best rag_accuracy achieved vs baseline
- What changes were kept
- What patterns emerged (what worked, what didn't)
- Current model configuration
- Suggested next hypotheses
- Whether to validate best result with larger dataset (`--max-samples 50000`)

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `No trained model found!` | Run `docker compose -f docker-compose.train.yml run --rm trainer train --max-samples 10000 --setup-rag` |
| `sims_vsi_spatial_data.csv` missing | Download or copy the 110MB CSV to project root |
| Import error for sentence-transformers | `pip install -r requirements.txt` |
| ChromaDB errors | Delete `chroma_db/` and re-run train with `--setup-rag` |
| OOM with large encoder | Use smaller model like `all-MiniLM-L6-v2`, or reduce `--max-samples` |
| Tests fail after edit | Check error, fix it, re-run `pytest tests/ -q` before continuing |
| Training hangs past 15 min (10K) | Kill with Ctrl+C, log as crash, git reset |
| Branch already exists | Choose a new tag; never reuse existing run branches |
| `results.tsv` looks corrupted | Check for commas in descriptions; must be tab-separated |
