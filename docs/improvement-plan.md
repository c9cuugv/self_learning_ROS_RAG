# RAG Spatial Reasoning — Accuracy Improvement Plan
**Project:** Self-Learning ROS 2 RAG Robot
**Goal:** Push RAG accuracy past 0.9200 baseline using better training data + autoresearch loop
**Date:** 2026-03-19
**Branch:** autoresearch/mar19

---

## Context & Current State

### What the model does
- Takes spatial reasoning questions: *"If I am standing by [A] and facing [B], is [C] to the left or right of [B]?"*
- Answers: binary — `"left"` or `"right"`
- Architecture: Sentence Transformer encoder → MLP classifier + ChromaDB RAG retrieval → ensemble vote

### Current metrics (as of last run)
| Metric | Value |
|--------|-------|
| Base accuracy | 0.9200 |
| RAG accuracy | 0.9200 |
| RAG improvement over base | +0.0000 |
| Agreement rate | 0.6400 |

### Why we're stuck at 0.9200
1. **Visual context is stripped** — questions reference `<image>` video frames, but processor.py removes those tokens. The model learned spurious text-pattern shortcuts (certain object pairs → always "left") instead of real spatial reasoning.
2. **Only 2.4% of data used** — dataset has 406,097 rows; training uses `--max-samples 10000`.
3. **RAG adds no value** — because both base model and RAG retrieve from the same text-pattern corpus, they fail on the same examples. No complementary signal.

### What we tried (all discarded, no gain)
| Experiment | Change | Result |
|------------|--------|--------|
| Exp7 | base_weight 0.6→0.55 | 0.9200 — no gain |
| Exp8 | top_k 5→10, min_sim 0.3→0.2 | 0.9200 — no gain |
| Exp9 | Defer to RAG when base_conf < 0.65 | 0.9200 — no gain |
| Exp10 | Encoder: MiniLM → mpnet-base-v2 | 0.8400 — WORSE (better encoder removed text shortcuts) |

---

## The 4-Phase Improvement Plan

---

### Phase 1 — Data Merger Script
**Goal:** Download StepGame + bAbI Task 17, convert to project CSV format, merge with existing data.

#### Why these datasets
| Dataset | License | Size | Why useful |
|---------|---------|------|------------|
| StepGame | MIT | 155,000 | Explicit left/right text labels, multi-hop spatial chains |
| bAbI Task 17 | CC-BY 3.0 | ~10,000 | Simple clean left/right/above/below, Facebook AI |

These datasets contain **real text-based spatial reasoning** — not visual shortcuts. Training on them teaches the model actual directional logic.

#### Target output format
The project CSV (`sims_vsi_spatial_data.csv`) has these columns:
```
id, conversations, type, data_source, video, source_file, question_type, fmt, original_split
```
The processor.py extracts `question` and `answer` from the `conversations` JSON field.

#### Merger script location
`data/merge_external_datasets.py`

#### Steps for Phase 1
1. Install `datasets` library (already in .venv if huggingface is present)
2. Download StepGame → filter `label in ["left", "right"]` → ~50K binary rows
3. Download bAbI Task 17 → extract directional Q&A pairs → ~8K rows
4. Convert both to project conversation format (matching processor.py parsing)
5. Write merged CSV to `data/external_spatial_data.csv`
6. Verify with: `python data/merge_external_datasets.py --dry-run`

#### Expected output
- `data/external_spatial_data.csv` — ~58,000 rows in project format
- Combined with existing 10K VSI rows → **~68,000 total training samples**

---

### Phase 2 — Retrain on Merged Data
**Goal:** Retrain base model + rebuild RAG store on 60K+ samples.

#### Command
```bash
cd "<project_root>"
source .venv/bin/activate
python main.py train \
  --data-file data/external_spatial_data.csv \
  --max-samples 60000 \
  --setup-rag
```

> **Note:** Check if `main.py train` accepts `--data-file` flag. If not, the merger script should output to a path that `data/processor.py` reads by default, OR add `--data-file` support to main.py.

#### Expected outcome
- New baseline accuracy: **0.93–0.96** (real spatial patterns vs text shortcuts)
- RAG agreement rate: should rise above 0.70 (better retrieval signal)
- RAG may now add positive improvement (+0.01 to +0.03)

#### Evaluation
```bash
python main.py evaluate --use-rag --max-samples 500
```
Log result in `results.tsv` as new baseline.

---

### Phase 3 — Re-run Autoresearch Loop
**Goal:** With better training data, retry experiments that previously showed no gain.

#### Why they may work now
With real spatial reasoning patterns (not text shortcuts):
- **Exp7 retry** (`base_weight=0.55`): RAG retrieves better neighbors → weighted voting meaningful
- **Exp8 retry** (`top_k=10, min_sim=0.2`): More relevant neighbors → higher RAG confidence
- **Exp9 retry** (defer to RAG on low base_conf): Base model has genuine uncertainty → RAG can correct it

#### New experiments to try (not previously tested)
| Exp | Hypothesis | File to edit |
|-----|------------|--------------|
| Exp11 | logistic classifier (simpler, less overfit) | `models/base_model.py` → `classifier_type="logistic"` + retrain |
| Exp12 | RAG fallback `"right"` may be wrong majority class — check and fix | `rag/retriever.py` line 73 |
| Exp13 | Softmax-weighted voting instead of ratio in disagreement | `models/rag_model.py` lines 82–93 |

#### Loop rules (unchanged)
- Keep if `rag_accuracy` strictly improves
- Discard (`git reset --hard HEAD~1`) if equal or worse
- Log every experiment to `results.tsv` (never git add this file)

---

### Phase 4 — Docker Full Dataset Training
**Goal:** Train on all 406,097 rows of `sims_vsi_spatial_data.csv` without bloating local workspace.

#### Dockerfile location
`Dockerfile.train`

#### Docker command
```bash
docker build -f Dockerfile.train -t rag-trainer .

docker run --rm \
  -v "/Volumes/APPLE HDD ST2000DM001 Media/Personal_Projects/new_learning/Self-Learning ROS 2 RAG Robot:/app" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  rag-trainer \
  python main.py train --max-samples 400000 --setup-rag
```

#### Why Docker for this
- Training 400K rows takes 30–60 min and significant RAM
- Docker keeps the process isolated — no temp files in workspace
- HDD volume mount = no data copying (reads CSV directly from HDD)
- HuggingFace cache mount = no re-downloading sentence transformer model

#### Expected outcome after Phase 4
- Model trained on 400K real VSI examples
- Accuracy ceiling raised to **0.95+**
- Run autoresearch loop one final time for fine-tuning

---

## File Checklist for Agent Execution

| File | Action | Phase |
|------|--------|-------|
| `data/merge_external_datasets.py` | CREATE new script | 1 |
| `main.py` | ADD `--data-file` flag to train command (if missing) | 1 |
| `Dockerfile.train` | CREATE new file | 4 |
| `results.tsv` | APPEND new baseline after Phase 2 retrain | 2 |
| `models/base_model.py` | EDIT for Exp11 (logistic classifier) | 3 |
| `rag/retriever.py` | EDIT for Exp12 (fallback class fix) | 3 |
| `models/rag_model.py` | EDIT for Exp13 (softmax voting) | 3 |

---

## Key Constraints (NEVER violate)
- `data/processor.py` — DO NOT EDIT
- `rag/vector_store.py` — DO NOT EDIT
- `sims_vsi_spatial_data.csv` — DO NOT EDIT
- Evaluation always uses `--max-samples 500` for fair comparison
- Do not install new packages outside existing requirements.txt

---

## Success Criteria
| Metric | Target |
|--------|--------|
| RAG accuracy after Phase 2 | ≥ 0.9300 |
| RAG improvement over base | ≥ +0.0100 |
| Agreement rate | ≥ 0.7000 |
| RAG accuracy after Phase 4 | ≥ 0.9500 |
