# Design Document: Grounded Spatial Agent

## Overview

The **Self-Learning Spatial Reasoning Agent** answers binary spatial questions of the form *"If I am standing by the {A} and facing the {B}, is the {C} to the left or the right of the {B}?"* → `"left"` / `"right"`. The current system encodes only the **question text** with a SentenceTransformer, feeds it to an sklearn classifier, ensembles it with a text-similarity RAG vote, and monitors a stream of predictions with an inverted **Kadane's algorithm** streak detector that triggers validation-gated self-retraining.

Training logs expose a fatal flaw: **train accuracy 92–96% but validation/test accuracy ~48–52%** — random performance on a balanced binary task. The root cause is not a modelling bug; it is a **grounding** problem. The left/right answer is a deterministic function of the scene *geometry* (camera pose + object positions in the room), and that signal is stripped away before the model ever sees the sample. Two identical question strings can have opposite answers in two different rooms. No text-only classifier or text-similarity RAG can recover this signal, so the classifier memorises training strings (high train acc) and collapses to a coin flip on unseen data. Critically, **the Kadane's self-learning loop is currently fine-tuning on noise** — it is doing careful, well-engineered work on a signal that does not exist.

This design is organised into two clearly separated phases:

- **Phase 1 — Data Grounding (the real goal, done first).** Feed the model the spatial signal it currently never sees, so it can beat random. The *source* of grounding is treated as an explicit early **decision point** with three fallbacks (simulator coordinates, vision embeddings, or an honest "cannot be grounded" outcome), gated by a **data-availability spike** that must run before any further work. Phase 1 also completes the plumbing surfaced during review: Supabase schema/migrations, a real model **inference** endpoint, wiring the self-learning loop to Supabase, and test/ops coverage. The Kadane's engine is preserved and reused unchanged.
- **Phase 2 — Prime Agent Integration (later layer).** Integrate [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) (MIT) literally as specified: a self-improving RLM harness built around a persistent IPython kernel ("Continual Harness" / Recursive Language Model) where tools/skills/sub-agents are Python code. It sits as an **agentic layer on top of the working Phase-1 system** and is explicitly **not** a fix for accuracy — grounding is the prerequisite.

> **Design principle carried throughout:** honesty over optimism. If the grounding data cannot be obtained, the design must *surface* the ~50% accuracy ceiling rather than hide it behind more model tuning.

---

## Phase 1 vs Phase 2 at a Glance

| Concern | Phase 1 — Data Grounding | Phase 2 — Prime Agent |
|---|---|---|
| Primary goal | Make the model beat random by feeding it spatial geometry | Add a self-improving agentic layer on top of a working system |
| Fixes accuracy? | **Yes** — this is the accuracy fix | **No** — depends on Phase 1 succeeding first |
| Key new artifact | `GroundedFeatureExtractor`, grounded `SpatialSample`, inference endpoint | `PrimeAgentAdapter`, agent skills, sandbox runtime |
| External deps | Simulator export / vision model / Supabase | Frontier LLM API keys, sandbox/compute runtime |
| Blocking gate | **Data-availability spike** (below) | Phase 1 model demonstrably > random on held-out test |
| Risk if skipped | Everything downstream operates on noise | System still works; just no agentic self-improvement |

---

# PHASE 1 — DATA GROUNDING

## The Grounding Data Decision Point (do this first)

Everything in Phase 1 hinges on **what grounding signal we can actually obtain**. This is the earliest and most important decision. We must NOT write feature-extraction or model code before resolving it, because each branch produces a different feature representation.

```mermaid
flowchart TD
    START([Start Phase 1]) --> SPIKE[Run Data Availability Spike]
    SPIKE --> Q1{Simulator object coords\n+ camera pose obtainable?}
    Q1 -->|Yes| A[Branch A: Geometric Grounding\ncompute deterministic/learnable\nleft-right features]
    Q1 -->|No| Q2{Raw video frames\navailable per sample?}
    Q2 -->|Yes| B[Branch B: Vision Grounding\nframe embeddings as features]
    Q2 -->|No| C[Branch C: Ungroundable\nSURFACE ~50% ceiling honestly\nStop; do not fine-tune on noise]
    A --> BUILD[Build GroundedFeatureExtractor + retrain]
    B --> BUILD
    C --> REPORT[Write grounding_report.md\nrecommend data acquisition]
    BUILD --> VALIDATE{Held-out test\naccuracy > 60%?}
    VALIDATE -->|Yes| DONE([Grounding confirmed])
    VALIDATE -->|No| C
```

### The three fallbacks

- **Branch A — Geometric grounding (preferred).** If the SIMS/VSI simulator can export per-object world coordinates and the camera/observer pose for each video, then left/right becomes an (essentially) *deterministic* geometric computation: transform the target object's position into the observer's facing-relative frame and read the sign of the lateral axis. Features are cheap, interpretable, and make the task learnable or even closed-form.
- **Branch B — Vision grounding.** If only video frames are available (no coordinates), extract frame embeddings from a pretrained vision (or video) encoder and use them — concatenated with the existing text embedding — as model features. This is heavier and only *learnable*, not deterministic, but it exposes real visual signal.
- **Branch C — Ungroundable (honest failure).** If neither coordinates nor frames can be obtained, the task is **not solvable above ~50%** from the available data. The design's obligation here is to **say so plainly**, stop the self-learning loop from fine-tuning on noise, and produce a `grounding_report.md` documenting what evidence would unblock the work. This is a legitimate, documented outcome — not a bug to paper over.

### The Data-Availability Spike (the experiment that gates everything)

A short, time-boxed investigation whose only job is to answer: *"Which branch are we in?"* — with evidence, before committing to feature/model work.

```pascal
ALGORITHM data_availability_spike()
OUTPUT: GroundingDecision {branch: A|B|C, evidence: report}

BEGIN
  // 1. Locate the source data referenced by SpatialSample.video_path / source_file
  csv_present   <- check_exists("sims_vsi_spatial_data.csv")
  video_present <- probe_any_video_paths(sample.video_path for a few samples)

  // 2. Branch A probe: can we get geometry?
  coords_probe  <- try_export_scene_metadata(simulator OR sidecar json/annotations)
      // look for object positions, bounding boxes, camera extrinsics, room graph
  IF coords_probe.has(object_positions AND camera_pose) THEN
      // Sanity check: recompute left/right for N labelled samples from geometry;
      // measure agreement with ground-truth answer.
      agreement <- geometric_oracle_agreement(labelled_sample_subset, N=200)
      IF agreement >= 0.95 THEN RETURN Decision(branch=A, evidence=coords_probe, agreement)
  END IF

  // 3. Branch B probe: can we get frames?
  IF video_present THEN
      frames_ok <- try_decode_frames(sample_subset)
      IF frames_ok THEN
          // Quick learnability check: train a tiny classifier on frame embeddings
          // for a small labelled subset; is val accuracy materially > 0.5?
          val_acc <- quick_vision_probe(sample_subset)
          IF val_acc >= 0.60 THEN RETURN Decision(branch=B, evidence={frames_ok, val_acc})
      END IF
  END IF

  // 4. Neither path yielded signal
  RETURN Decision(branch=C, evidence={csv_present, video_present, coords_probe, notes})
END
```

**Exit criteria (must be met before leaving the spike):**
- A written `grounding_report.md` recording which branch was selected and the evidence (geometric-oracle agreement %, or vision-probe val accuracy, or the explicit reasons for Branch C).
- For Branch A: a reproducible geometric oracle that scores ≥ 0.95 agreement with labelled answers on a ≥ 200-sample subset.
- For Branch B: a quick vision probe scoring materially above 0.5 (target ≥ 0.60) on a held-out subset.
- For Branch C: an explicit statement of the accuracy ceiling and the concrete data that would unblock Branch A or B.

---

## Architecture

This section covers the High-Level Design: current vs target architecture diagrams and system-level data flow.

### Current system (as-built)

```mermaid
graph TD
    subgraph Current["CURRENT SYSTEM — text-only (accuracy ~50%)"]
        Q["Question TEXT only\n(all visual grounding stripped)"] --> ENC["SentenceTransformer\nall-MiniLM-L6-v2"]
        ENC --> CLF["sklearn MLP / LogReg\nleft/right + confidence"]
        Q --> RAGr["RAG retriever\nChromaDB cosine top-k\nanswer-distribution vote"]
        CLF --> ENS["Ensemble\n0.6 base + 0.4 RAG"]
        RAGr --> ENS
        ENS --> PT["PerformanceTracker\n(Kadane's streak detection)"]
        PT --> RT["Retrainer\nvalidation-gated fine-tune"]
        RT -. fine-tunes on NOISE .-> CLF
        ENS --> API["FastAPI\n(logs predictions only,\nnever runs the model)"]
        API --> SB[(Supabase\nno migrations committed)]
    end
```

Problems visible above and confirmed in review:
1. The classifier never sees geometry → memorises text → ~50% on unseen data.
2. The API **logs** predictions but has **no inference endpoint** — the model is never actually served over HTTP.
3. Supabase tables (`predictions`, `performance_snapshots`, `training_runs`) are used in code but **no schema/migrations are committed**.
4. The self-learning loop persists to JSON/JSONL locally; the README implies Supabase persistence but the code does not wire it.
5. Tests cover only `kadanes`, `processor`, `performance_tracker` — nothing for models, RAG, retrainer, or API.

### Target system (Phase 1 grounded)

```mermaid
graph TD
    subgraph Target["TARGET SYSTEM — grounded (accuracy > random)"]
        RAW["Raw sample\nquestion + scene reference"] --> GFE["GroundedFeatureExtractor\n(Branch A geometry\nOR Branch B vision)"]
        GFE --> FV["GroundedFeatureVector\n[text_emb | grounding_features]"]
        FV --> GM["GroundedSpatialModel\nclassifier over combined features"]
        GM --> INF["/api/predict\nreal inference endpoint"]
        GM --> ENS2["Ensemble (optional)\nbase + RAG"]
        INF --> PT2["PerformanceTracker\n(Kadane's — UNCHANGED)"]
        PT2 --> RT2["Retrainer\nvalidation-gated (UNCHANGED core)"]
        RT2 -. fine-tunes on REAL signal .-> GM
        INF --> DB["SupabasePersistence\n(new: loop <-> DB wiring)"]
        PT2 --> DB
        RT2 --> DB
        DB --> SB[(Supabase\npredictions / snapshots /\ntraining_runs\n+ committed migrations)]
    end
    GATE{{"Grounding Decision\nBranch A / B / C"}} -.selects.-> GFE
```

## Components and Interfaces

### Component responsibilities (Phase 1)

| Component | Status | Responsibility |
|---|---|---|
| `data/processor.py` — `SpatialSample` | **Changed** | Carry a scene reference (`scene_id`, `video_path`) and optional grounding payload so downstream can attach geometry/frames. |
| `grounding/feature_extractor.py` — `GroundedFeatureExtractor` | **New** | Turn a sample into a `GroundedFeatureVector`. Branch A: geometry features. Branch B: vision-frame embeddings. Branch C: raises/records "ungroundable". |
| `grounding/geometry.py` | **New (Branch A)** | Deterministic geometric oracle + geometric feature computation (observer-relative lateral sign). |
| `grounding/vision.py` | **New (Branch B)** | Frame decode + pretrained vision-encoder embeddings. |
| `models/base_model.py` — `GroundedSpatialModel` | **Changed** | Train/predict over the *combined* feature vector (text ⊕ grounding), not text alone. Keeps save/load/fine_tune contract. |
| `models/rag_model.py` | **Reused** | Optional ensemble; unchanged interface (still valid once base model is grounded). |
| `rag/*` | **Reused** | ChromaDB store + retriever unchanged. |
| `self_learning/kadanes.py` | **Reused, unchanged** | Inverted Kadane's streak detection — the preserved core innovation. |
| `self_learning/performance_tracker.py` | **Reused** | Rolling window, `should_retrain()`, cooldown, plateau. |
| `self_learning/retrainer.py` | **Reused, extended** | Same validation-gated logic; now also emits records to Supabase. |
| `api/inference.py` + `/api/predict` | **New** | Load grounded model once; run real inference over HTTP; log result. |
| `api/supabase_client.py` + migrations | **Extended** | Add committed SQL migrations for all three tables. |
| `self_learning/supabase_sink.py` — `SupabasePersistence` | **New** | Wire tracker/retrainer events to Supabase (the plumbing the README implies). |
| ops: `.env.example`, pinned `requirements.txt`, CI | **New** | Reproducible setup + test gate. |

---

## Data Models

### Grounded feature representation (new)

The key data-model change: a sample is no longer "just a question". It carries a **grounding payload**, and the model input becomes a **combined feature vector**.

```python
from dataclasses import dataclass, field
from typing import Optional, Literal
import numpy as np

Branch = Literal["A_geometry", "B_vision", "C_ungrounded"]

@dataclass
class ScenePose:
    """Branch A: observer/camera pose + target position in world frame."""
    observer_pos: tuple[float, float, float]      # (x, y, z) of observer
    facing_dir: tuple[float, float, float]         # unit vector observer faces
    up_dir: tuple[float, float, float]             # world up (for handedness)
    target_pos: tuple[float, float, float]         # (x, y, z) of target object

@dataclass
class GroundingPayload:
    """What the extractor was able to obtain for a sample."""
    branch: Branch
    pose: Optional[ScenePose] = None               # Branch A
    frame_embedding: Optional[np.ndarray] = None   # Branch B (vision encoder out)
    available: bool = True                          # False => Branch C for this sample

@dataclass
class GroundedFeatureVector:
    """Model input: text embedding concatenated with grounding features."""
    text_emb: np.ndarray                            # existing MiniLM embedding
    grounding_feats: np.ndarray                     # geometry feats OR frame emb
    branch: Branch

    def concat(self) -> np.ndarray:
        return np.concatenate([self.text_emb, self.grounding_feats])
```

Updated `SpatialSample` contract (additive, backward-compatible):

```python
@dataclass
class SpatialSample:
    id: str
    question: str
    answer: str                      # 'left' | 'right'
    observer_object: str
    facing_object: str
    target_object: str
    question_type: str
    video_path: str = ""
    source_file: str = ""
    # --- new grounding fields ---
    scene_id: str = ""                              # links sample to a scene/room
    grounding: Optional["GroundingPayload"] = None  # attached by extractor
```

**Validation rules**
- `answer ∈ {left, right}` (already enforced in `load_dataset`).
- Branch A: `pose` present and all vectors finite; `facing_dir` non-zero.
- Branch B: `frame_embedding` shape matches the configured vision encoder dim.
- Branch C: `grounding.available == False` → sample is excluded from training and flagged in the grounding report (never silently fed to the model).

### Supabase schema (new — committed migrations)

Currently the tables are referenced in `supabase_client.py` but no schema exists in the repo. Add `supabase/migrations/0001_init.sql`:

```sql
-- 0001_init.sql — schema for the self-learning spatial agent

create table if not exists predictions (
    id            bigint generated always as identity primary key,
    question      text        not null,
    predicted     text        not null check (predicted in ('left','right')),
    actual        text        not null check (actual   in ('left','right')),
    correct       boolean     not null,
    score         int         not null check (score in (-1, 1)),
    confidence    real        not null default 0.0 check (confidence between 0 and 1),
    branch        text        not null default 'unknown',   -- A_geometry|B_vision|C_ungrounded
    scene_id      text,
    created_at    timestamptz not null default now()
);
create index if not exists predictions_created_at_idx on predictions (created_at desc);

create table if not exists performance_snapshots (
    id                     bigint generated always as identity primary key,
    total_predictions      int         not null,
    correct_predictions    int         not null,
    accuracy               real        not null,
    cumulative_score       int         not null,
    moving_avg_accuracy    real        not null,
    worst_streak_sum       int,
    worst_streak_severity  text,
    needs_retraining       boolean     not null default false,
    created_at             timestamptz not null default now()
);
create index if not exists snapshots_created_at_idx on performance_snapshots (created_at desc);

create table if not exists training_runs (
    id                   bigint generated always as identity primary key,
    severity             text        not null,
    streak_sum           int         not null,
    streak_length        int         not null,
    misclassified_count  int         not null,
    finetune_samples     int         not null,
    learning_rate        real        not null,
    accepted             boolean     not null default false,  -- was the checkpoint kept?
    pre_val_accuracy     real,
    post_val_accuracy    real,
    metrics              jsonb       not null default '{}'::jsonb,
    created_at           timestamptz not null default now()
);
create index if not exists training_runs_created_at_idx on training_runs (created_at desc);
```

Migration note: `predictions.branch` / `scene_id` and `training_runs.accepted` / `pre_val_accuracy` / `post_val_accuracy` are the columns needed to record grounding provenance and the retrainer's existing accept/reject decision, which today is only logged to a local JSONL file.

---

## Low-Level Design (Phase 1)

### 1. Grounded feature extractor

```python
class GroundedFeatureExtractor:
    """
    Produces a GroundedFeatureVector for a sample according to the
    grounding branch selected by the data-availability spike.

    Branch A: geometry features (deterministic-ish, cheap, interpretable).
    Branch B: pretrained vision-encoder frame embeddings.
    Branch C: not groundable -> caller must exclude the sample.
    """

    def __init__(self, branch: Branch, text_encoder, vision_encoder=None):
        self.branch = branch
        self.text_encoder = text_encoder          # existing MiniLM
        self.vision_encoder = vision_encoder       # Branch B only

    def extract(self, sample: SpatialSample) -> GroundedFeatureVector:
        text_emb = self.text_encoder.encode([sample.question])[0]
        if self.branch == "A_geometry":
            feats = self._geometry_features(sample.grounding.pose)
        elif self.branch == "B_vision":
            feats = self._vision_features(sample)
        else:  # C_ungrounded
            raise UngroundableSample(sample.id)
        return GroundedFeatureVector(text_emb, feats, self.branch)
```

**Preconditions**
- `sample.grounding` is populated by the spike/loader before `extract` is called.
- Branch A: `sample.grounding.pose` is a valid `ScenePose`.
- Branch B: `self.vision_encoder is not None` and frames are decodable.

**Postconditions**
- Returns a `GroundedFeatureVector` whose `concat()` has a fixed, branch-consistent dimensionality.
- Branch C never returns a vector — it raises `UngroundableSample`, guaranteeing ungroundable data never reaches the model.

#### Branch A: geometric feature computation (deterministic core)

```pascal
ALGORITHM geometry_features(pose)
INPUT: pose = {observer_pos, facing_dir, up_dir, target_pos}
OUTPUT: feature vector making left/right linearly separable

BEGIN
  // Build an observer-relative orthonormal frame
  f  <- normalize(pose.facing_dir)            // forward
  u  <- normalize(pose.up_dir)                // up
  r  <- normalize(cross(f, u))                // right = forward x up (handedness fixed)

  // Vector from observer to target
  d  <- pose.target_pos - pose.observer_pos

  lateral   <- dot(d, r)     // >0 => right, <0 => left   (THE signal)
  forward   <- dot(d, f)     // depth in front of observer
  vertical  <- dot(d, u)     // height offset
  bearing   <- atan2(lateral, forward)

  ASSERT is_finite(lateral)
  // sign(lateral) is the deterministic oracle answer:
  //   left  if lateral < 0 ; right if lateral > 0
  RETURN [lateral, forward, vertical, bearing, sign(lateral)]
END
```

**Loop invariants:** none (straight-line vector math). **Postcondition:** `sign(lateral)` equals the ground-truth answer whenever the exported geometry is correct — this is exactly what the spike's `geometric_oracle_agreement` measures. When agreement is ~1.0, the model can be near-perfect; the learnable features still let the classifier absorb small pose/label noise.

#### Branch B: vision feature computation

```pascal
ALGORITHM vision_features(sample)
INPUT: sample with decodable video_path
OUTPUT: pooled frame embedding

BEGIN
  frames <- decode_frames(sample.video_path, max_frames=K)   // e.g. K=8
  ASSERT len(frames) > 0
  embs   <- [ vision_encoder.embed(frame) for frame in frames ]
  // temporal pooling -> single vector
  RETURN mean_pool(embs)     // or attention pool; keep dim fixed
END
```

**Postcondition:** returns a fixed-dim embedding regardless of frame count; empty/undecodable video → treated as Branch C for that sample (excluded + logged).

### 2. Updated model input contract

```python
class GroundedSpatialModel(SpatialReasoningModel):
    """
    Same public API as the existing SpatialReasoningModel
    (train / predict / evaluate / fine_tune / save / load)
    but operates on GroundedFeatureVector.concat(), not text alone.
    """

    def __init__(self, extractor: GroundedFeatureExtractor,
                 classifier_type: str = "mlp", random_state: int = 42):
        super().__init__(classifier_type=classifier_type, random_state=random_state)
        self.extractor = extractor

    def _features(self, samples: list[SpatialSample]) -> np.ndarray:
        vecs = []
        for s in samples:
            if s.grounding is None or not s.grounding.available:
                continue  # ungroundable -> excluded (never trained on noise)
            vecs.append(self.extractor.extract(s).concat())
        return np.vstack(vecs)

    def train(self, samples, val_samples=None) -> dict: ...
    def predict(self, sample: SpatialSample) -> tuple[str, float]: ...
```

**Contract change that matters:** `predict` now takes a **`SpatialSample`** (which carries the grounding payload), not a bare `question: str`. The old text-only `predict(question)` signature is what made grounding impossible; callers (`predict.py`, `main.py`, the API) are updated to pass full samples with an attached `GroundingPayload`.

**Preconditions:** model trained; each sample has `grounding.available == True`.
**Postconditions:** returns `(left|right, confidence)`; deterministic for Branch A when geometry is exact.

### 3. Inference endpoint (new — the API currently can't run the model)

```python
# api/inference.py
class InferenceService:
    """Loads the grounded model once and serves predictions."""
    def __init__(self, model_dir: str, extractor: GroundedFeatureExtractor):
        self.model = GroundedSpatialModel(extractor)
        self.model.load(model_dir)

    def predict(self, req: "PredictRequest") -> "PredictResponse":
        sample = build_sample_from_request(req)     # attaches GroundingPayload
        pred, conf = self.model.predict(sample)
        return PredictResponse(predicted=pred, confidence=conf,
                               branch=sample.grounding.branch)
```

```python
# api/routes.py  (new endpoint)
class PredictRequest(BaseModel):
    question: str
    scene_id: str | None = None          # Branch A: resolve pose from scene store
    pose: ScenePoseModel | None = None    # or pass pose directly
    video_path: str | None = None         # Branch B

class PredictResponse(BaseModel):
    predicted: str                        # left | right
    confidence: float
    branch: str

@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    try:
        resp = inference_service.predict(body)
        # log to Supabase without an 'actual' (unknown at inference time)
        db.insert_prediction_inference(resp, body)   # actual=None allowed
        return resp
    except UngroundableSample:
        raise HTTPException(422, "Sample cannot be grounded; prediction refused")
```

**Security note:** `/api/predict` sits behind the existing `X-API-Key` middleware (it is not in the public-paths allowlist), so it is authenticated by default. Confirm CORS `allow_methods` still covers POST (it does).

**Postcondition:** returns a real model prediction; refuses (422) rather than guessing on ungroundable input — consistent with the honesty principle.

### 4. Self-learning ↔ Supabase wiring (new)

The Kadane's engine and retrainer logic are **unchanged**; we add a persistence sink so the loop's events reach Supabase (today they only hit local JSON/JSONL).

```python
# self_learning/supabase_sink.py
class SupabasePersistence:
    """Bridges tracker/retrainer events to Supabase tables."""

    def on_prediction(self, rec: PredictionRecord, branch: str, scene_id: str):
        db.insert_prediction({
            "question": rec.question, "predicted": rec.predicted,
            "actual": rec.actual, "confidence": rec.confidence,
            "branch": branch, "scene_id": scene_id,
        })

    def on_snapshot(self, snap: PerformanceSnapshot):
        db.insert_snapshot(flatten_snapshot(snap))   # includes worst_streak_*

    def on_training_run(self, log_entry: dict):
        db.insert_training_run(project_training_fields(log_entry))  # incl. accepted
```

Wiring points (minimal, non-invasive):
- `PerformanceTracker.record_prediction(...)` → call `sink.on_prediction(...)`.
- `PerformanceTracker.get_snapshot(...)` (periodic) → `sink.on_snapshot(...)`.
- `SelfLearningRetrainer.retrain(...)` end → `sink.on_training_run(log_entry)` (the `log_entry` already contains `severity`, `streak_sum`, `accepted`, `pre/post_val_accuracy`).

```pascal
ALGORITHM self_learning_episode(sample, model, tracker, retrainer, sink)
BEGIN
  pred, conf <- model.predict(sample)                 // grounded prediction
  rec        <- tracker.record_prediction(sample.question, pred, sample.answer, conf)
  sink.on_prediction(rec, sample.grounding.branch, sample.scene_id)

  IF tracker.should_retrain() THEN                    // Kadane's streak — UNCHANGED
     entry <- retrainer.check_and_retrain()           // validation-gated — UNCHANGED
     IF entry is a training run THEN sink.on_training_run(entry)
  END IF

  IF episode_index MOD 50 == 0 THEN
     sink.on_snapshot(tracker.get_snapshot())
  END IF
END
```

### 5. Preserving the Kadane's engine

No changes to `kadanes.py`. The `StreakResult`, `find_worst_streak`, severity tiers (`healthy/minor/warning/critical/severe`), and `needs_retraining` all remain. The upgrade is purely that the **scores fed into it are now meaningful** — once the model is grounded, a `-5` streak reflects a real regression rather than random noise, so `should_retrain()` and the retrainer's validation gate finally do useful work.

---

## Correctness Properties

These are the invariants the grounded system must uphold. They anchor both the property-based tests below and the honesty principle.

### Property 1: Grounding determinism (Branch A)
For every valid `ScenePose`, `predict` is deterministic, and when the exported geometry is exact, the prediction equals `sign(lateral)` from the geometric oracle.

### Property 2: Handedness symmetry (Branch A)
Reflecting a scene across the observer's forward axis flips the answer exactly (`left ↔ right`).

### Property 3: No training on noise
For any sample stream, no sample with `grounding.available == False` (Branch C) ever appears in the model's training feature matrix, and `/api/predict` returns 422 rather than guessing on it.

### Property 4: Kadane's engine preserved
For every score list, `find_worst_streak(s).worst_sum ≤ 0`, equals the brute-force minimum contiguous-subarray sum, and severity is monotonic non-increasing as `worst_sum` decreases. (Regression guard — the engine is reused unchanged.)

### Property 5: Meaningful retraining
The validation gate only persists a checkpoint when `post_val_accuracy > best_accuracy`; otherwise it rolls back. (Reused retrainer behaviour, now operating on real signal.)

### Property 6: Honest ceiling
If the data-availability spike selects Branch C, the system reports the ~50% ceiling in `grounding_report.md` and does not ship a model presented as better than random.

## Error Handling

### Ungroundable sample at inference
**Condition:** request cannot be grounded (no pose, no decodable frames, or Branch C). **Response:** `GroundedFeatureExtractor.extract` raises `UngroundableSample`; `/api/predict` returns HTTP 422. **Recovery:** caller supplies scene geometry or frames; the sample is never answered by a coin flip.

### Grounding convention mismatch (Branch A)
**Condition:** geometry exports but handedness/axis convention is wrong (oracle agreement < 0.95). **Response:** the spike blocks progression to model work and flags the mismatch. **Recovery:** fix the frame/handedness convention in `geometry.py`, re-run the oracle check.

### Missing Supabase schema / credentials
**Condition:** tables absent or `SUPABASE_URL`/`SUPABASE_ANON_KEY` unset. **Response:** `api/config.py` already raises on missing creds; CI applies `0001_init.sql` against a test DB so missing-table errors surface pre-deploy. **Recovery:** run migrations; populate `.env` from `.env.example`.

### Supabase write failure during self-learning
**Condition:** `SupabasePersistence` write fails mid-loop. **Response:** log and continue the local loop (local JSON/JSONL remains the source of truth for the run); the sink is best-effort so a DB outage never halts learning. **Recovery:** replay unsynced records on reconnect.

### Prime Agent runtime unavailable (Phase 2)
**Condition:** frontier-LLM API or sandbox unreachable, or budget exhausted. **Response:** `PrimeAgentAdapter` fails closed and the Phase-1 system continues operating normally without the agentic layer. **Recovery:** restore credentials/sandbox or raise `AgentBudget`.

## Testing Strategy

### Unit tests (fill the current gaps: models / rag / retrainer / api)
- `GroundedFeatureExtractor`: Branch A geometry vector correctness; Branch B fixed-dim pooling; Branch C raises `UngroundableSample`.
- `geometry.py`: `sign(lateral)` matches known left/right cases (target directly left/right/front/behind).
- `GroundedSpatialModel`: train/predict round-trip; ungroundable samples excluded from `_features`.
- `InferenceService` / `/api/predict`: returns valid prediction; 422 on ungroundable; auth required.
- `SupabasePersistence`: correct row shapes (mock the Supabase client).

### Property-based testing
**Library:** `hypothesis` (Python).
- **Determinism (Branch A):** ∀ valid `ScenePose`, `predict` is deterministic and equals the geometric oracle when geometry is exact.
- **Handedness invariance:** reflecting the scene across the observer's forward axis flips the answer (`left ↔ right`).
- **Kadane's preserved invariants (regression guard):** ∀ score lists, `find_worst_streak(s).worst_sum ≤ 0` and equals the brute-force minimum-subarray sum; severity monotonic in `worst_sum`.
- **Exclusion invariant:** ∀ sample streams containing ungroundable samples, none appear in the training feature matrix.

### Integration tests
- End-to-end self-learning episode with a mock Supabase sink: prediction → snapshot → (forced streak) → training run rows all written.
- Grounded model on a labelled subset must score **> 0.60** held-out (the concrete success bar from the spike). If it cannot, the pipeline reports Branch C rather than shipping a coin flip.

### Ops
- `.env.example` (SUPABASE_URL, SUPABASE_ANON_KEY, API_KEY, CORS_ORIGINS, LLM keys for Phase 2).
- Pin `requirements.txt`; add CI running `pytest` + the migration apply check.

---

# PHASE 2 — PRIME AGENT INTEGRATION

> **Prerequisite gate:** Phase 2 begins only after Phase 1 demonstrates the grounded model beats random on held-out test. Prime Agent does **not** fix accuracy; running it on an ungrounded (~50%) model just spends frontier-LLM tokens to critique noise.

## What Prime Agent is (as specified)

[Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) (MIT) is a self-improving RLM (Recursive Language Model) coding/research agent harness. Its defining trait is a **single persistent IPython kernel** — the "Continual Harness" — in which **tools, skills, and sub-agents are all Python code** executed in that live kernel. It requires:
- **Frontier-LLM API access** (the reasoning engine driving the agent), and
- **A sandbox / compute runtime** to safely execute the kernel's Python.

## Integration boundary

Prime Agent is integrated as an **external dependency** sitting *on top of* the working Phase-1 system, behind a thin adapter. The Phase-1 system remains fully functional without it.

```mermaid
graph TD
    subgraph P1["Phase 1 (must be working)"]
        GM["GroundedSpatialModel\n> random on held-out"]
        LOOP["Kadane's self-learning loop\n+ Supabase persistence"]
        API1["/api/predict + REST API"]
    end

    subgraph P2["Phase 2 — agentic layer"]
        ADP["PrimeAgentAdapter\n(our boundary interface)"]
        PA["Prime Agent\nContinual Harness / RLM\npersistent IPython kernel"]
        SKILLS["Skills (Python in kernel):\n- answer_spatial_question\n- critique_prediction\n- drive_self_improvement"]
    end

    LLM["Frontier LLM API\n(keys, cost)"]
    SBX["Sandbox / compute runtime"]

    ADP --> PA
    PA --> SKILLS
    PA --> LLM
    PA --> SBX
    SKILLS -->|calls| API1
    SKILLS -->|reads metrics| LOOP
    ADP -. optional .-> GM
```

**Two integration modes (either/both):**
1. **Answerer / critic:** an LLM agent that answers or critiques spatial questions, using the Phase-1 model + retrieved context as tools it can call.
2. **Self-improvement driver:** the agent inspects Kadane's streaks and training-run history (from Supabase) and proposes/executes improvements (e.g., new features, data acquisition tasks) inside its sandboxed kernel.

## Prime Agent adapter (interface)

```python
# agent/prime_adapter.py
class PrimeAgentAdapter:
    """
    Thin boundary between our system and the Prime Agent harness.
    Keeps Prime Agent an optional, swappable external dependency.
    """
    def __init__(self, llm_config: LLMConfig, sandbox: SandboxRuntime,
                 spatial_api_base: str, api_key: str):
        self.harness = PrimeAgentHarness(llm=llm_config, sandbox=sandbox)  # external
        self._register_skills(spatial_api_base, api_key)

    def _register_skills(self, api_base: str, api_key: str) -> None:
        # Skills are Python code injected into the persistent IPython kernel.
        self.harness.register_skill("answer_spatial_question",
                                    make_answer_skill(api_base, api_key))
        self.harness.register_skill("critique_prediction",
                                    make_critique_skill(api_base, api_key))
        self.harness.register_skill("drive_self_improvement",
                                    make_improvement_skill(api_base, api_key))

    def answer(self, question: str, scene_ref: dict) -> AgentAnswer:
        """Mode 1: agent answers/critiques a spatial question."""
        return self.harness.run(task=build_answer_task(question, scene_ref))

    def improve(self, budget: AgentBudget) -> ImprovementReport:
        """Mode 2: agent inspects metrics and drives self-improvement."""
        return self.harness.run(task=build_improvement_task(budget))
```

**Preconditions:** valid frontier-LLM credentials; a provisioned sandbox; Phase-1 API reachable and its model grounded (> random). **Postconditions:** returns structured results; all kernel code runs inside the sandbox; token/compute spend bounded by `AgentBudget`.

---

## Risks and Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Grounding data unavailable (Branch C)** — accuracy stays ~50% | **Critical** | The spike surfaces this *first* and honestly; we stop fine-tuning on noise, write `grounding_report.md`, and recommend concrete data acquisition. This is a documented outcome, not a hidden failure. |
| Simulator geometry exportable but handedness/frame convention wrong | High | Geometric-oracle agreement check (≥0.95 on 200 samples) catches convention errors before model work. |
| Vision branch is only weakly learnable | Medium | Quick vision probe must clear ≥0.60 before committing; otherwise fall back to Branch C. |
| Self-learning loop reinforced noise historically | High (existing) | Grounding makes streak signal meaningful; validation gate already rolls back non-improving checkpoints. |
| Missing Supabase migrations → runtime failures | Medium | Commit `0001_init.sql`; CI applies migrations against a test DB. |
| API served without inference (current) | Medium | New authenticated `/api/predict` endpoint + `InferenceService`. |
| **Prime Agent operational weight** — frontier-LLM API keys, sandbox, and compute cost | High | Keep Prime Agent optional behind `PrimeAgentAdapter`; enforce `AgentBudget` token/compute caps; gate Phase 2 on a working Phase-1 model so tokens aren't spent critiquing noise. |
| Prime Agent mistaken for an accuracy fix | Medium | Documented explicitly: grounding (Phase 1) is the prerequisite; Prime Agent adds agentic self-improvement, not spatial signal. |
| Sandbox executes arbitrary Python (RLM skills) | High | Run only within Prime Agent's sandbox runtime; never grant it production DB write creds beyond scoped API key. |

## Dependencies

**Phase 1:** existing stack (sentence-transformers, sklearn, chromadb, fastapi, supabase-py, python-dotenv) + Branch-dependent additions:
- Branch A: simulator export tooling / scene-metadata parser (no heavy deps).
- Branch B: a pretrained vision (or video) encoder + a frame decoder (e.g., torchvision/decord-class libraries).
- Ops: pinned `requirements.txt`, `.env.example`, CI, committed `supabase/migrations/`.

**Phase 2:** [`prime-agent`](https://github.com/PrimeIntellect-ai/prime-agent) (MIT) as an external dependency, frontier-LLM API credentials, and a sandbox/compute runtime.
