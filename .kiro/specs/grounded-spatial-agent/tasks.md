# Implementation Plan: Grounded Spatial Agent

## Overview

This plan implements the two-phase design in Python (the existing stack: sentence-transformers,
sklearn, chromadb, fastapi, supabase-py, hypothesis for property tests).

**Phase 1 — Data Grounding** is the accuracy fix and MUST be completed first. It begins with the
**Data-Availability Spike (Task 3 / Requirement 1)**, which is the gating work item: it produces a
recorded `Grounding_Decision` (Branch A geometry / Branch B vision / Branch C ungroundable). No
`GroundedFeatureExtractor` or `GroundedSpatialModel` work may run until that decision exists, and
Branch C stops the pipeline honestly (writes `grounding_report.md`, trains nothing).

**Phase 2 — Prime Agent Integration** (Tasks 16–18) is **gated and optional until Phase 1 passes**.
It may only begin after the grounded model demonstrably beats random (measured Held-Out Accuracy
> 0.60 on a labelled held-out subset of at least 200 samples, Task 15 / Requirement 14).

The Kadane's engine in `self_learning/kadanes.py` is preserved unchanged (Requirement 11): no task
rewrites it — only regression and property tests are added around it.

## Tasks

### Phase 1 — Data Grounding

- [x] 1. Extend sample data model with scene reference and grounding payload
  - [x] 1.1 Add grounding data structures and extend `SpatialSample`
    - In `data/processor.py` add `Branch = Literal["A_geometry","B_vision","C_ungrounded"]`, and dataclasses `ScenePose`, `GroundingPayload`, `GroundedFeatureVector` (with `concat()`), plus an `UngroundableSample` exception in a new `grounding/exceptions.py`
    - Add additive, backward-compatible fields to `SpatialSample`: non-empty `scene_id` and optional `grounding: Optional[GroundingPayload]`
    - Implement validation rules: `answer ∈ {left,right}`, Branch A pose vectors finite / non-zero facing, Branch B embedding shape check
    - _Requirements: 5.5_
  - [ ]* 1.2 Write unit tests for data structures and validation
    - Test `GroundedFeatureVector.concat()` ordering (text first, grounding second), `scene_id` non-empty enforcement, and pose validation rejections
    - _Requirements: 5.1, 5.2_

- [x] 2. Implement Branch A geometric oracle and features (prerequisite for the spike's Branch A probe)
  - [x] 2.1 Implement `grounding/geometry.py` oracle and feature computation
    - Build observer-relative orthonormal frame (`f=normalize(facing)`, `u=normalize(up)`, `r=normalize(cross(f,u))`), compute `lateral=dot(d,r)`, `forward`, `vertical`, `bearing`
    - Oracle rule: `lateral < 0 → left`, `lateral > 0 → right`; return feature vector `[lateral, forward, vertical, bearing, sign(lateral)]`
    - Reject as invalid (raise `UngroundableSample`) when `|lateral| ≤ 1e-6`, any non-finite value, facing/up norm ≤ 1e-6, or collinear facing-up (cross norm ≤ 1e-6)
    - _Requirements: 2.1, 2.2, 2.3, 2.7_
  - [ ]* 2.2 Write property test for Branch A determinism and oracle-exactness
    - **Property 1: Grounding determinism (Branch A)** — hypothesis-generated valid `ScenePose` values yield bit-identical repeated predictions, and equal `sign(lateral)` when geometry is exact
    - **Validates: Requirements 2.4, 2.5** (≥100 iterations)
  - [ ]* 2.3 Write property test for handedness symmetry
    - **Property 2: Handedness symmetry (Branch A)** — reflecting a nonzero-lateral scene across the observer's forward axis flips `left ↔ right`
    - **Validates: Requirements 2.6** (≥100 iterations)
  - [ ]* 2.4 Write unit tests for known geometry cases
    - Target directly left / right / front / behind produce expected oracle answers or invalid rejection on the forward axis
    - _Requirements: 2.2, 2.3_

- [ ] 3. **Data-Availability Spike — FIRST work item; GATES all grounded feature/model tasks (Task 4+)**
  - [x] 3.1 Implement Branch A probe (geometric-oracle agreement)
    - In `grounding/spike.py`, parse simulator object coordinates + camera pose for ≥200 labelled samples and compute Geometric_Oracle agreement (proportion matching ground-truth); select Branch A when agreement ≥ 0.95
    - _Requirements: 1.2, 1.3_
  - [ ] 3.2 Implement Branch B probe (vision learnability)
    - When Branch A coordinates are unavailable, decode ≥ configured count of sample videos to frames, train a Vision_Probe on a labelled split, measure Held-Out Accuracy on a disjoint ≥100-sample subset; select Branch B when accuracy ≥ 0.60 (uses the frame decode/embed helper from Task 5.1)
    - _Requirements: 1.4, 1.5_
  - [ ] 3.3 Implement spike orchestrator with precedence and time-box
    - Evaluate branches in order A → B → C, record the first branch meeting its threshold; fall back to Branch C when neither qualifies before the time-box elapses; persist a `Grounding_Decision`
    - Enforce the gate: expose a check that grounded model training cannot proceed while no `Grounding_Decision` is recorded
    - _Requirements: 1.1, 1.6, 1.7, 1.9_
  - [x] 3.4 Write `grounding_report.md` from the spike outcome
    - Record selected branch, measured metrics (oracle agreement / probe accuracy), evaluated sample counts, and per-branch data availability
    - _Requirements: 1.8_

- [x] 4. Implement Grounded Feature Extractor — Branch A path (gated on Task 3 Grounding_Decision = A)
  - [x] 4.1 Implement `grounding/feature_extractor.py` combined-vector extraction (Branch A)
    - Encode question text (existing MiniLM), compute Branch A geometry features, and concatenate text-first / grounding-second into a fixed-dim `GroundedFeatureVector`
    - Raise `UngroundableSample` for Branch C decisions and for Branch A samples with unavailable/invalid grounding payload; never emit a vector in those cases
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 7.2_
  - [ ]* 4.2 Write unit tests for extractor Branch A and exclusion
    - Verify fixed combined dimensionality per branch, correct concat order, and that ungroundable payloads raise `UngroundableSample`
    - _Requirements: 5.1, 5.2, 7.2, 7.3_

- [ ] 5. Implement Branch B vision grounding (gated on Task 3 Grounding_Decision = B)
  - [ ] 5.1 Implement `grounding/vision.py` frame decode + pooled embedding
    - Decode ≥1 and ≤ configured max frames from `video_path`, embed each with the pretrained vision encoder, and mean/attention-pool to a single fixed-dim embedding equal to the configured encoder output dim, invariant to frame count
    - Deterministic: identical `video_path` under identical config yields the identical pooled embedding
    - _Requirements: 3.1, 3.2, 3.3, 3.4_
  - [ ] 5.2 Add Branch B path to the feature extractor
    - Extend `grounding/feature_extractor.py` so Branch B concatenates text embedding with the pooled frame embedding; treat undecodable video (no frame) as an Ungroundable_Sample and emit no features
    - _Requirements: 3.5, 7.2, 7.3_
  - [ ]* 5.3 Write unit tests for Branch B pooling and undecodable handling
    - Fixed-dim pooling across varying frame counts, determinism, and undecodable → `UngroundableSample`
    - _Requirements: 3.2, 3.3, 3.4, 3.5_

- [ ] 6. Implement Branch C honest ungroundable outcome (gated on Task 3 Grounding_Decision = C)
  - [ ] 6.1 Implement Branch C halt-and-report enforcement
    - When the decision is Branch C: block grounded model training/promotion/serving, refuse promote/serve requests, and ensure no model is presented as better than chance (0.48–0.52 band)
    - Extend `grounding_report.md` writing to state the ~50% ceiling, enumerate concrete data that would unblock Branch A (coords + pose) and Branch B (decodable frames) with a noted gap when unidentifiable, and retain the Branch C result (never delete/hide/reclassify)
    - **Property 6: Honest ceiling** — a Branch C decision produces the report and ships no better-than-random model
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6_

- [x] 7. Implement Grounded Spatial Model over the combined feature vector
  - [x] 7.1 Implement `GroundedSpatialModel` in `models/base_model.py`
    - Accept a `SpatialSample` (not bare text) for predict; reject bare question text with a clear error; build training matrix by excluding samples whose grounding payload is unavailable and retaining available ones
    - Return exactly `left` or `right` with confidence in [0.0, 1.0]; on ungroundable predict input, decline with an ungroundable error without mutating loaded model state
    - Preserve base-model train / predict / evaluate / fine-tune / save / load contracts
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 7.1_
  - [x] 7.2 Implement held-out evaluation and grounding success gate
    - Compute Held-Out Accuracy as fraction matching labels; mark successfully grounded only if strictly > 0.60; when ≤ 0.60 report a Branch C outcome and do not ship the model
    - _Requirements: 6.6, 6.7_
  - [ ]* 7.3 Write property test for no-training-on-noise exclusion
    - **Property 3: No training on noise** — for any generated sample stream, no `grounding.available == False` sample appears in the training feature matrix
    - **Validates: Requirements 7.1, 7.3** (≥100 iterations)
  - [ ]* 7.4 Write unit tests for the model contract
    - Train/predict round-trip; bare-text rejection; ungroundable-predict error leaves state unchanged
    - _Requirements: 6.1, 6.3, 6.4_

- [x] 8. Preserve the Kadane's streak-detection engine (no rewrite — tests only)
  - [x]* 8.1 Write property test for Kadane's preserved invariants
    - **Property 4: Kadane's engine preserved** — for any score list, `find_worst_streak(s).worst_sum ≤ 0`, equals the brute-force minimum contiguous-subarray sum, and severity is non-increasing as `worst_sum` decreases; empty list → sum 0 + healthy tier
    - **Validates: Requirements 11.4, 11.5, 11.6, 11.7** (≥100 iterations)
  - [ ]* 8.2 Write regression tests pinning engine, severity tiers, and trigger behaviour
    - Snapshot severity-tier boundaries and retraining-trigger outputs against the pre-refactor baseline to guard against accidental changes to `kadanes.py`
    - _Requirements: 11.1, 11.2, 11.3_

- [x] 9. Commit Supabase schema and migrations
  - [x] 9.1 Author `supabase/migrations/0001_init.sql`
    - Define `predictions`, `performance_snapshots`, `training_runs` with `create table if not exists`; `predictions` includes non-null `branch` and `scene_id`; `training_runs` includes boolean `accepted` and numeric `pre_val_accuracy` / `post_val_accuracy` in [0.0, 1.0]
    - _Requirements: 9.1, 9.4, 9.5_
  - [x] 9.2 Enforce credential validation in `api/config.py`
    - Raise identifying errors and halt before any persistence connection when `SUPABASE_URL`/`SUPABASE_ANON_KEY` are unset/empty, or set-but-invalid (malformed URL / rejected key)
    - _Requirements: 9.6, 9.7_
  - [ ]* 9.3 Write migration idempotency/apply test
    - Apply `0001_init.sql` to an empty DB (creates all three tables) and re-apply over existing tables without altering data or erroring
    - _Requirements: 9.2, 9.3_

- [x] 10. Wire self-learning events to Supabase
  - [x] 10.1 Implement `self_learning/supabase_sink.py` `SupabasePersistence`
    - Implement `on_prediction` (includes branch + scene_id), `on_snapshot` (includes worst-streak fields), `on_training_run` (accept decision + pre/post val accuracy); add non-invasive wiring hooks in `PerformanceTracker.record_prediction`, snapshot production, and retrainer completion
    - _Requirements: 10.1, 10.3, 10.4_
  - [x] 10.2 Add validation, retry, and local-fallback semantics
    - Reject writes missing branch/scene_id (log missing field, retain locally); on write failure retry up to 3 times with payload preserved, log after final retry, and continue the local loop with local storage as source of truth
    - _Requirements: 10.2, 10.5_
  - [ ]* 10.3 Write unit tests for the sink with a mocked Supabase client
    - Verify row shapes for each event type, missing-field rejection, and retry-then-fallback behaviour
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

- [x] 11. Implement the authenticated inference endpoint
  - [x] 11.1 Implement `api/inference.py` `InferenceService`
    - Load the `GroundedSpatialModel` exactly once and reuse the instance; fail to start with a model-unavailable error if it cannot load; log served predictions to Supabase best-effort (actual permitted absent) — return the prediction and record the failure if logging fails
    - _Requirements: 8.1, 8.2, 8.5, 8.6_
  - [x] 11.2 Add authenticated `/api/predict` route in `api/routes.py`
    - Behind existing `X-API-Key` middleware; for a valid key + groundable sample return `{predicted, confidence, branch}` within 2s; return 401 (no answer, not logged) when key invalid; return 422 with ungroundable body when the sample cannot be grounded, and never add refused samples to training/fine-tune data
    - _Requirements: 8.3, 8.4, 7.4, 7.5_
  - [x]* 11.3 Write API tests for the endpoint
    - Valid authenticated prediction shape; 422 on ungroundable; 401 on missing/invalid key
    - _Requirements: 8.3, 8.4, 7.4_

- [x] 12. Extend the validation-gated retrainer (preserve core logic)
  - [x] 12.1 Wire retrainer outcomes to the persistence sink
    - At `SelfLearningRetrainer.retrain(...)` completion emit `sink.on_training_run(log_entry)` carrying severity, streak fields, `accepted`, and pre/post validation accuracy; keep the validation-gate decision logic unchanged
    - _Requirements: 12.1, 12.2, 12.3_
  - [ ]* 12.2 Write retrainer validation-gate tests
    - **Property 5: Meaningful retraining** — a checkpoint is persisted and `best_accuracy` updated only when post-val > best; otherwise rollback to previous checkpoint marked rejected; no-validation-set path persists via legacy path recording "without validation gating"
    - **Validates: Requirements 12.3, 12.4, 12.5, 12.6** (≥100 iterations)

- [x] 13. Operational setup and CI
  - [x] 13.1 Add `.env.example`
    - List every variable needed to start the API and retrainer (`SUPABASE_URL`, `SUPABASE_ANON_KEY`, `API_KEY`, `CORS_ORIGINS`, Phase-2 LLM keys) with a one-line description and placeholder/default each
    - _Requirements: 13.2_
  - [x] 13.2 Pin `requirements.txt` to exact versions
    - Convert every direct dependency to `==` exact pins; no unbounded/range specifiers
    - _Requirements: 13.3_
  - [x] 13.3 Add CI pipeline running tests + migration apply
    - CI runs the full test suite and applies all committed migrations against a dedicated test DB, completing within 30 minutes; fail with a non-successful result identifying the failed test/migration and rolling back/discarding test-DB changes; configure property-based tests to run ≥100 iterations
    - _Requirements: 13.4, 13.5, 13.6_
  - [ ]* 13.4 Add coverage gate for the four components
    - Configure coverage so models, RAG, retrainer, and API each have ≥1 automated test and the combined line coverage across the four is ≥80%
    - _Requirements: 13.1_

- [ ] 14. Checkpoint — Phase 1 complete
  - Ensure all tests pass, ask the user if questions arise.

- [x] 15. Verify the Phase 1 → Phase 2 grounding gate
  - [x] 15.1 Implement and run the held-out gate measurement
    - Directly measure Held-Out Accuracy on a labelled held-out test subset of ≥200 samples (not a pre-computed flag); record whether measured accuracy > 0.60. This measured result is the gate that authorizes Phase 2.
    - _Requirements: 14.1, 14.2_

### Phase 2 — Prime Agent Integration (GATED: do not start until Task 15 shows measured Held-Out Accuracy > 0.60; blocked entirely under Branch C)

- [ ] 16. Phase 2 gating enforcement and documentation
  - [ ] 16.1 Implement the Phase 2 gate check
    - Block Phase 2 Prime Agent integration while measured Held-Out Accuracy is not > 0.60 on ≥200 labelled samples; block entirely when the Grounding_Decision is Branch C and record the block as a documented Branch C outcome
    - _Requirements: 14.1, 14.2, 14.3_
  - [ ] 16.2 Document Prime Agent as a non-accuracy agentic layer
    - Add docs stating Prime Agent adds agentic self-improvement and its activation does not by itself change model Held-Out Accuracy; grounding (Phase 1) is the prerequisite
    - _Requirements: 14.4_

- [ ] 17. Implement the Prime Agent adapter and integration modes
  - [ ] 17.1 Implement `agent/prime_adapter.py` `PrimeAgentAdapter`
    - Wrap the external Prime Agent harness as the sole boundary (no other component invokes Prime Agent directly); register skills as Python code in the persistent kernel; implement answerer-and-critic mode (uses the grounded model via `/api/predict` as a callable tool) and self-improvement mode (inspects Kadane's streaks + training-run history), enforcing exactly one active mode at a time
    - Execute all agent-generated actions inside the sandbox in every mode; apply external effects only through a defined allow-listed interface; on tool/skill failure abort the action, return an error indication, and preserve system state
    - _Requirements: 15.1, 15.2, 15.3, 15.4, 15.5, 15.6, 15.7, 15.8_
  - [ ]* 17.2 Write adapter unit tests
    - Single-active-mode enforcement, sandbox-only action execution, allow-listed effect boundary, and failure-abort-with-state-preserved
    - _Requirements: 15.2, 15.5, 15.8_

- [ ] 18. Implement Agent Budget, fail-closed behaviour, scoped credentials, and sandbox enforcement
  - [ ] 18.1 Implement `agent/budget.py` and integrate into the adapter
    - Enforce an operator-configured `Agent_Budget` (max cumulative tokens + max compute-spend per window); reject activity before execution when it would exceed the budget, retaining window totals
    - Fail closed on frontier-LLM/sandbox timeout (default 30s) or budget exhaustion by halting agent activity while Phase-1 continues; record an operator-visible fail-closed event indicating the trigger
    - Execute all agent-generated Python only inside the sandbox; reject execution submitted outside it; provision the sandbox with no production DB write credentials, accessing external resources only via a scoped, operation-restricted API key
    - _Requirements: 16.1, 16.2, 16.3, 16.4, 16.5, 16.6, 16.7_
  - [ ]* 18.2 Write budget/fail-closed/sandbox tests
    - Budget reject-before-execute with totals retained, fail-closed on timeout and on exhaustion with Phase-1 continuity + operator-visible event, and rejection of out-of-sandbox execution
    - _Requirements: 16.2, 16.3, 16.4, 16.6_

- [ ] 19. Final checkpoint — ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional (tests) and can be skipped for a faster MVP; core implementation tasks are never optional.
- The Data-Availability Spike (Task 3 / R1) is the first work item and gates all grounded feature/model tasks (Task 4+). Branch C stops the pipeline honestly and trains nothing.
- Phase 2 (Tasks 16–18) is gated on Task 15 showing measured Held-Out Accuracy > 0.60 on ≥200 samples, and is blocked entirely under Branch C.
- `self_learning/kadanes.py` is preserved unchanged (R11); Task 8 adds only regression/property tests around it.
- Property-based tests use `hypothesis` at ≥100 iterations (R13.6): Properties 1 & 2 (Task 2), Property 3 (Task 7.3), Property 4 (Task 8.1), Property 5 (Task 12.2), Property 6 (Task 6.1).
- Each task references the requirement IDs it implements for traceability.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "2.1", "5.1", "8.1", "8.2", "9.1", "13.1", "13.2"] },
    { "id": 2, "tasks": ["2.2", "2.3", "2.4", "3.1", "3.2", "9.2"] },
    { "id": 3, "tasks": ["3.3", "9.3", "10.1"] },
    { "id": 4, "tasks": ["3.4", "10.2"] },
    { "id": 5, "tasks": ["4.1", "6.1", "10.3"] },
    { "id": 6, "tasks": ["4.2", "5.2"] },
    { "id": 7, "tasks": ["5.3", "7.1"] },
    { "id": 8, "tasks": ["7.2", "7.3", "7.4", "11.1"] },
    { "id": 9, "tasks": ["11.2", "12.1"] },
    { "id": 10, "tasks": ["11.3", "12.2", "13.3", "13.4"] },
    { "id": 11, "tasks": ["15.1"] },
    { "id": 12, "tasks": ["16.1", "16.2"] },
    { "id": 13, "tasks": ["17.1"] },
    { "id": 14, "tasks": ["18.1"] },
    { "id": 15, "tasks": ["17.2", "18.2"] }
  ]
}
```
