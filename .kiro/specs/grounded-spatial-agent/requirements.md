# Requirements Document

## Introduction

The **Self-Learning Spatial Reasoning Agent** answers binary spatial questions of the form *"If I am standing by the {A} and facing the {B}, is the {C} to the left or the right of the {B}?"* with `"left"` or `"right"`. The current system reaches 92–96% training accuracy but only ~48–52% on held-out data — random performance on a balanced binary task — because the left/right answer is a deterministic function of scene geometry that is stripped away before the model sees the sample.

This document derives requirements from the approved design. It is organised into two clearly separated phases:

- **Phase 1 — Data Grounding** (the accuracy fix, done first): resolve where the spatial signal comes from via a gated data-availability spike, feed that signal to the model through a combined feature vector, complete missing plumbing (authenticated inference endpoint, committed Supabase migrations, self-learning persistence, tests, and ops), and preserve the Kadane's streak-detection engine unchanged.
- **Phase 2 — Prime Agent Integration** (a later agentic layer): integrate the Prime Agent self-improving RLM harness on top of a working Phase-1 system, behind a thin adapter, gated on Phase 1 beating random.

A design principle runs throughout: **honesty over optimism**. If grounding data cannot be obtained (Branch C), the system must surface the ~50% accuracy ceiling in a report rather than hide it behind more model tuning. Branch C is a legitimate documented outcome, not a hidden failure.

## Glossary

- **Spatial_Agent**: The overall self-learning spatial reasoning system.
- **Data_Availability_Spike**: The time-boxed investigation that determines which grounding branch (A, B, or C) applies, run before any feature or model work.
- **Grounding_Decision**: The recorded outcome of the spike, one of Branch A (geometry), Branch B (vision), or Branch C (ungroundable), with supporting evidence.
- **Geometric_Oracle**: The deterministic Branch A computation that derives left/right from observer-relative lateral sign of the target position.
- **Vision_Probe**: The Branch B quick classifier trained on frame embeddings to test learnability.
- **Grounded_Feature_Extractor**: The component that turns a `SpatialSample` into a `GroundedFeatureVector` (text embedding concatenated with grounding features) per the selected branch.
- **Grounded_Feature_Vector**: The combined model input vector `[text_emb | grounding_feats]`.
- **Grounded_Spatial_Model**: The classifier that trains and predicts over the combined feature vector and takes a `SpatialSample` (not bare question text).
- **Spatial_Sample**: The data record carrying question, answer, `scene_id`, and an optional grounding payload.
- **Grounding_Report**: The `grounding_report.md` artifact documenting the selected branch, evidence, and (for Branch C) the data that would unblock grounding.
- **Inference_Service**: The component that loads the grounded model once and serves predictions over HTTP.
- **Predict_Endpoint**: The authenticated `/api/predict` HTTP endpoint.
- **Supabase_Persistence**: The sink that wires self-learning prediction, snapshot, and training-run events to Supabase.
- **Kadanes_Engine**: The inverted Kadane's-algorithm streak detector in `self_learning/kadanes.py`, preserved unchanged.
- **Performance_Tracker**: The component that maintains the rolling prediction window and calls the Kadane's engine.
- **Retrainer**: The validation-gated self-retraining component.
- **CI_Pipeline**: The continuous-integration workflow running tests and the migration-apply check.
- **Prime_Agent_Adapter**: The thin boundary component wrapping the external Prime Agent harness.
- **Prime_Agent**: The external self-improving RLM harness (persistent IPython kernel / Continual Harness).
- **Agent_Budget**: The cap on token/compute spend enforced on Prime Agent activity.
- **Ungroundable_Sample**: A sample whose grounding payload is unavailable (Branch C), which must never enter training and must be refused at inference.
- **Held_Out_Accuracy**: Accuracy measured on data not used during training.

## Requirements

### Requirement 1: Data-Availability Spike and Grounding Decision Point

**User Story:** As a machine-learning engineer, I want a gated data-availability spike that selects the grounding branch before any model work, so that feature and model code is only built once the available spatial signal is known.

#### Acceptance Criteria

1. WHEN Phase 1 begins, THE Spatial_Agent SHALL run the Data_Availability_Spike to completion before any Grounded_Feature_Extractor or Grounded_Spatial_Model code is exercised for grounding.
2. WHEN at least 200 labelled samples provide parseable simulator object coordinates and camera pose, THE Data_Availability_Spike SHALL compute Geometric_Oracle agreement as the proportion of those labelled samples whose Geometric_Oracle output equals the ground-truth answer.
3. IF Geometric_Oracle agreement is at least 0.95 over the evaluated labelled subset, THEN THE Data_Availability_Spike SHALL record a Grounding_Decision of Branch A.
4. WHEN simulator coordinates or camera pose are not parseable for the required sample count AND at least a configured number of sample videos decode to one or more frames, THE Data_Availability_Spike SHALL train a Vision_Probe on a labelled training split and measure Held_Out_Accuracy on a disjoint held-out subset of at least 100 labelled samples.
5. IF the Vision_Probe Held_Out_Accuracy, expressed as a normalized rate in the inclusive range 0.0 to 1.0, is at least 0.60, THEN THE Data_Availability_Spike SHALL record a Grounding_Decision of Branch B.
6. THE Data_Availability_Spike SHALL evaluate branches in precedence order Branch A, then Branch B, then Branch C, and SHALL record the first branch whose qualifying threshold is met.
7. IF neither Branch A nor Branch B qualifying evidence is obtained before the spike time-box elapses, THEN THE Data_Availability_Spike SHALL record a Grounding_Decision of Branch C.
8. WHEN the Data_Availability_Spike completes, THE Grounding_Report SHALL record the selected branch, the measured metrics, the evaluated sample counts, and the per-branch data availability.
9. WHILE no Grounding_Decision has been recorded in the Grounding_Report, THE Spatial_Agent SHALL NOT proceed to grounded model training.

### Requirement 2: Branch A Geometric Grounding

**User Story:** As a machine-learning engineer, I want left/right derived from scene geometry when coordinates are available, so that the answer is grounded in a deterministic, interpretable spatial signal.

#### Acceptance Criteria

1. WHERE the Grounding_Decision is Branch A, THE Grounded_Feature_Extractor SHALL compute geometry features from the sample's `ScenePose` consisting of observer position, facing direction, up direction, and target position.
2. WHEN computing geometry features, THE Geometric_Oracle SHALL derive the answer from the sign of the target's lateral component in the observer-relative frame, where a lateral value less than 0 denotes `left` and a lateral value greater than 0 denotes `right`.
3. IF the absolute value of the lateral component is at most 1e-6 (target on the observer's forward axis, where left/right is undefined), THEN THE Grounded_Feature_Extractor SHALL reject the sample as invalid rather than produce a feature vector.
4. WHEN the same valid `ScenePose` is supplied two or more times under the same model configuration, THE Grounded_Spatial_Model SHALL return a bit-identical prediction each time.
5. WHERE the exported geometry is exact, THE Grounded_Spatial_Model prediction SHALL equal the Geometric_Oracle answer derived from `sign(lateral)`.
6. WHEN a scene with a nonzero lateral component is reflected across the observer's forward axis, THE Geometric_Oracle SHALL flip the answer from `left` to `right` and from `right` to `left`.
7. IF a `ScenePose` contains a non-finite value, a facing direction with Euclidean norm at most 1e-6, an up direction with Euclidean norm at most 1e-6, or a collinear facing-up pair (forward-up cross-product norm at most 1e-6), THEN THE Grounded_Feature_Extractor SHALL reject the sample as invalid, emit no feature vector, and return an invalid-sample indication to the caller.

### Requirement 3: Branch B Vision Grounding

**User Story:** As a machine-learning engineer, I want frame embeddings used as grounding features when only video is available, so that real visual signal reaches the model even without coordinates.

#### Acceptance Criteria

1. WHERE the Grounding_Decision is Branch B, THE Grounded_Feature_Extractor SHALL decode at least 1 and at most a configured maximum number of frames from the sample's `video_path` and produce a single pooled frame embedding as the grounding features.
2. WHEN pooling the decoded frame embeddings, THE Grounded_Feature_Extractor SHALL return an embedding whose dimensionality is identical for every Branch B sample and does not vary with the number of frames decoded (from 1 up to the configured maximum).
3. THE Grounded_Feature_Extractor SHALL produce a grounding-feature vector whose dimensionality is exactly equal to the configured vision-encoder output dimension.
4. WHEN the same `video_path` is decoded more than once under the same configuration, THE Grounded_Feature_Extractor SHALL produce the identical pooled frame embedding each time.
5. IF a sample's `video_path` cannot be decoded into at least one frame, THEN THE Grounded_Feature_Extractor SHALL treat that sample as an Ungroundable_Sample and SHALL NOT emit grounding features for it.

### Requirement 4: Branch C Honest Ungroundable Outcome

**User Story:** As a project stakeholder, I want an honest documented outcome when the data cannot be grounded, so that the team stops training on noise rather than shipping a coin flip.

#### Acceptance Criteria

1. WHERE the Grounding_Decision is Branch C, THE Spatial_Agent SHALL halt grounded model training such that no Grounded_Spatial_Model is trained, promoted, or served on Branch C data.
2. WHERE the Grounding_Decision is Branch C, THE Spatial_Agent SHALL NOT present, publish, or ship any model as performing better than chance, where chance is defined as Held_Out_Accuracy within the 0.48 to 0.52 band on the balanced binary task.
3. WHEN the Data_Availability_Spike records a Grounding_Decision of Branch C, THE Grounding_Report SHALL state the accuracy ceiling as approximately 50% (Held_Out_Accuracy within the 0.48 to 0.52 band).
4. WHEN the Data_Availability_Spike records a Grounding_Decision of Branch C, THE Grounding_Report SHALL enumerate the concrete data requirements that would unblock Branch A (simulator object coordinates with camera pose) and Branch B (decodable video frames), and SHALL proceed with a partial enumeration, noting the gap, when a requirement for a given branch cannot be identified.
5. WHERE the Grounding_Decision is Branch C, THE Grounding_Report SHALL retain the Branch C outcome as a documented result and SHALL NOT delete, hide, or reclassify it as a suppressed error.
6. IF a request is made to promote or serve a Grounded_Spatial_Model while the Grounding_Decision is Branch C, THEN THE Spatial_Agent SHALL reject the request and preserve the Branch C Grounding_Report.

### Requirement 5: Grounded Feature Extraction and Combined Feature Vector

**User Story:** As a machine-learning engineer, I want a combined feature vector of text embedding plus grounding features, so that the model finally receives the spatial signal it currently never sees.

#### Acceptance Criteria

1. WHEN extracting features for a groundable Spatial_Sample, THE Grounded_Feature_Extractor SHALL produce a Grounded_Feature_Vector formed by concatenating the text embedding first and the branch-specific grounding features immediately after, with no other segments and no reordering.
2. THE Grounded_Feature_Vector SHALL have a fixed total dimensionality equal to the sum of the text-embedding dimension and the branch-specific grounding-feature dimension, and that total dimensionality SHALL be identical for every sample within the same branch.
3. IF the Grounding_Decision is Branch C, THEN THE Grounded_Feature_Extractor SHALL raise an Ungroundable_Sample signal for the sample and SHALL NOT return a Grounded_Feature_Vector.
4. IF a Spatial_Sample under Branch A or Branch B has an unavailable or invalid grounding payload, THEN THE Grounded_Feature_Extractor SHALL raise an Ungroundable_Sample signal and SHALL NOT return a Grounded_Feature_Vector for that sample.
5. THE Spatial_Sample SHALL carry a non-empty `scene_id` identifying its scene for every sample, and MAY carry an optional grounding payload that is absent when the sample's grounding data is unavailable.

### Requirement 6: Grounded Spatial Model

**User Story:** As a machine-learning engineer, I want the model to predict over the combined feature vector from a full sample, so that predictions depend on grounded geometry or vision rather than question text alone.

#### Acceptance Criteria

1. WHEN invoked for prediction, THE Grounded_Spatial_Model SHALL accept a Spatial_Sample as its input and SHALL reject bare question text with an error indicating that a Spatial_Sample is required.
2. WHEN building its training feature matrix, THE Grounded_Spatial_Model SHALL exclude every sample whose grounding payload is unavailable and SHALL retain every sample whose grounding payload is available.
3. WHEN predicting on a groundable Spatial_Sample, THE Grounded_Spatial_Model SHALL return an answer equal to exactly one of `left` or `right`, together with a confidence value in the inclusive range 0.0 to 1.0.
4. IF prediction is requested on a Spatial_Sample whose grounding payload is unavailable, THEN THE Grounded_Spatial_Model SHALL decline to produce a `left` or `right` answer and SHALL return an error indicating the sample is ungroundable, without altering the loaded model state.
5. THE Grounded_Spatial_Model SHALL expose and preserve the train, predict, evaluate, fine-tune, save, and load operations of the base model, each retaining the base model's input and output contract.
6. WHEN evaluated on a labelled held-out subset, THE Grounded_Spatial_Model SHALL compute Held_Out_Accuracy as the fraction of held-out samples whose predicted answer matches the label, and SHALL be considered successfully grounded only if Held_Out_Accuracy is strictly greater than 0.60.
7. IF Held_Out_Accuracy is less than or equal to 0.60, THEN THE Spatial_Agent SHALL report a Branch C outcome and SHALL NOT ship the Grounded_Spatial_Model.

### Requirement 7: No Training or Inference on Ungroundable Data

**User Story:** As a project stakeholder, I want ungroundable data kept out of training and refused at inference, so that the system never fine-tunes on or guesses at noise.

#### Acceptance Criteria

1. THE Grounded_Spatial_Model training feature matrix SHALL contain zero Ungroundable_Sample entries.
2. WHEN the Grounded_Feature_Extractor encounters an Ungroundable_Sample, THE Grounded_Feature_Extractor SHALL record that sample's `scene_id` and the reason it is ungroundable in the Grounding_Report.
3. WHEN the Grounded_Feature_Extractor encounters an Ungroundable_Sample, THE Grounded_Feature_Extractor SHALL exclude that sample from feature extraction, from the training feature matrix, and from held-out evaluation.
4. IF the Predict_Endpoint receives a request whose sample cannot be grounded under the active Grounding_Decision branch, THEN THE Predict_Endpoint SHALL reject the request with HTTP status 422 and a response body indicating the request was ungroundable, without returning a predicted answer or confidence.
5. IF the Predict_Endpoint rejects a request as ungroundable, THEN THE Predict_Endpoint SHALL NOT add the request's sample to any training or fine-tuning data.

### Requirement 8: Authenticated Inference Endpoint

**User Story:** As an API consumer, I want a real authenticated inference endpoint, so that the trained model can actually be served over HTTP instead of only logging predictions.

#### Acceptance Criteria

1. WHEN the Inference_Service starts, THE Inference_Service SHALL load the Grounded_Spatial_Model exactly once and reuse the same loaded model instance across all subsequent prediction requests.
2. IF the Grounded_Spatial_Model cannot be loaded at Inference_Service startup, THEN THE Inference_Service SHALL fail to start and surface an error indicating the model is unavailable rather than begin serving the Predict_Endpoint.
3. WHEN the Predict_Endpoint receives a request bearing a valid API key for a groundable sample, THE Predict_Endpoint SHALL return, within 2 seconds, a response containing the predicted answer of `left` or `right`, a confidence value between 0.0 and 1.0 inclusive, and the grounding branch of `A` or `B`.
4. IF a request to the Predict_Endpoint lacks a valid API key, THEN THE Predict_Endpoint SHALL reject the request with HTTP status 401, return no predicted answer, and not log the request as a prediction.
5. WHEN a prediction is served for an authenticated groundable request, THE Inference_Service SHALL log the prediction to Supabase with the actual answer permitted to be absent at inference time.
6. IF logging a served prediction to Supabase fails, THEN THE Inference_Service SHALL still return the prediction response to the caller and record the logging failure rather than fail the request.

### Requirement 9: Committed Supabase Schema and Migrations

**User Story:** As an operator, I want committed database migrations for all tables, so that the schema is reproducible and missing-table errors surface before deployment.

#### Acceptance Criteria

1. THE Spatial_Agent repository SHALL include a committed migration file at `supabase/migrations/0001_init.sql` that defines the `predictions`, `performance_snapshots`, and `training_runs` tables.
2. WHEN the migration `supabase/migrations/0001_init.sql` is applied to an empty Supabase database, THE Spatial_Agent SHALL create all three tables (`predictions`, `performance_snapshots`, `training_runs`) without error and report completion.
3. IF the migration `supabase/migrations/0001_init.sql` is applied to a database where any of the three tables already exists, THEN THE Spatial_Agent SHALL complete without altering existing data and without raising an error.
4. THE `predictions` table SHALL include the grounding-provenance columns `branch` and `scene_id`, each constrained to be non-null on insert.
5. THE `training_runs` table SHALL include a column recording the retrainer's accept decision as a boolean and two columns recording pre-validation and post-validation accuracy, each a numeric value in the range 0.0 to 1.0 inclusive.
6. IF either required Supabase credential (`SUPABASE_URL` or `SUPABASE_ANON_KEY`) is unset or empty at configuration load, THEN THE Spatial_Agent SHALL raise an error identifying the missing credential and SHALL halt before establishing any persistence connection.
7. IF either required Supabase credential is set but invalid at configuration load (for example a malformed URL or a rejected key), THEN THE Spatial_Agent SHALL raise an error identifying the invalid credential and SHALL halt before establishing any persistence connection.

### Requirement 10: Self-Learning to Supabase Persistence

**User Story:** As an operator, I want the self-learning loop wired to Supabase, so that prediction, snapshot, and training-run events are persisted as the README implies.

#### Acceptance Criteria

1. WHEN the Performance_Tracker records a prediction, THE Supabase_Persistence SHALL write exactly one prediction row that includes the grounding branch identifier and the `scene_id`, and SHALL do so within 5 seconds of the record event.
2. IF a prediction record is missing the grounding branch identifier or the `scene_id`, THEN THE Supabase_Persistence SHALL reject the write, log the rejection with the missing field name, and retain the record in local storage.
3. WHEN a performance snapshot is produced, THE Supabase_Persistence SHALL write exactly one snapshot row that includes the worst-streak fields, and SHALL do so within 5 seconds of snapshot production.
4. WHEN the Retrainer completes a training run, THE Supabase_Persistence SHALL write exactly one training-run row that includes the accept decision (accepted or rejected), the pre-validation accuracy, and the post-validation accuracy, each accuracy expressed as a value between 0.0 and 1.0 inclusive.
5. IF a Supabase_Persistence write fails during the self-learning loop, THEN THE Supabase_Persistence SHALL immediately retry the write up to 3 times with the failing payload preserved, log the failure with an indication of the affected row type after the final retry, and allow the local loop to continue with local storage as the source of truth without data loss.

### Requirement 11: Preserve the Kadane's Streak-Detection Engine

**User Story:** As a maintainer, I want the Kadane's engine preserved unchanged, so that the core streak-detection innovation keeps its guarantees while now operating on meaningful signal.

#### Acceptance Criteria

1. THE Kadanes_Engine streak-detection logic SHALL remain identical to its pre-refactor baseline version.
2. THE Kadanes_Engine severity tiers SHALL remain identical to their pre-refactor baseline version.
3. THE Kadanes_Engine retraining-trigger behaviour SHALL remain identical to its pre-refactor baseline version.
4. FOR ALL score lists containing at least one failure (a score of -1), THE Kadanes_Engine SHALL return a worst-streak sum less than or equal to zero. (For all-correct or empty windows, where no bad streak exists, the engine reports a non-negative sum in the healthy tier.)
5. FOR ALL non-empty score lists, THE Kadanes_Engine worst-streak sum SHALL equal the brute-force minimum contiguous-subarray sum.
6. FOR ALL pairs of score lists, THE Kadanes_Engine SHALL assign a severity that is no less severe for the list with the smaller worst-streak sum (severity is non-increasing as the worst-streak sum decreases).
7. WHEN given an empty score list, THE Kadanes_Engine SHALL return a worst-streak sum of zero with the healthy severity tier and without raising an error.

### Requirement 12: Validation-Gated Retraining

**User Story:** As a machine-learning engineer, I want retraining gated on validation improvement, so that only checkpoints that actually improve accuracy are kept.

#### Acceptance Criteria

1. WHEN the Performance_Tracker worst-streak severity threshold is exceeded AND the Retrainer is not in cooldown AND no data plateau has been reached, THE Retrainer SHALL perform a validation-gated fine-tune.
2. WHEN performing a validation-gated fine-tune, THE Retrainer SHALL fine-tune on recent misclassified samples and then measure post-validation accuracy on the held-out validation set.
3. WHEN the Retrainer session starts, THE Retrainer SHALL initialise the best recorded accuracy from the model's initial validation accuracy.
4. IF a fine-tuned checkpoint's post-validation accuracy is strictly greater than the best validation accuracy recorded since session start, THEN THE Retrainer SHALL persist the checkpoint, update the best recorded accuracy, and record the outcome as accepted.
5. IF a fine-tuned checkpoint's post-validation accuracy is less than or equal to the best validation accuracy recorded since session start, THEN THE Retrainer SHALL reload the previous checkpoint and record the outcome as rejected.
6. IF no validation set is available, THEN THE Retrainer SHALL skip the validation gate and MAY persist the fine-tuned checkpoint through the non-validation (legacy) persistence path, recording that the checkpoint was persisted without validation gating.

### Requirement 13: Test Coverage and Operational Setup

**User Story:** As a maintainer, I want tests and reproducible ops in place, so that models, RAG, retrainer, and API are covered and the environment can be reproduced.

#### Acceptance Criteria

1. THE Spatial_Agent test suite SHALL include at least one automated test for each of the four components (models, RAG, retrainer, and API), and SHALL achieve a minimum line coverage of 80% measured across those four components combined.
2. THE Spatial_Agent repository SHALL include a `.env.example` file that lists every configuration variable required to start the API and retrainer, with each variable named and accompanied by a one-line description and a placeholder or default value.
3. THE Spatial_Agent repository SHALL include a `requirements.txt` in which every direct dependency is pinned to an exact version (using the `==` operator), with no unbounded or range-based version specifiers.
4. WHEN the CI_Pipeline runs, THE CI_Pipeline SHALL execute the complete test suite and apply all committed migrations against a dedicated test database, completing within 30 minutes.
5. IF any test fails or any migration fails to apply during a CI_Pipeline run, THEN THE CI_Pipeline SHALL terminate with a non-successful result and report the identity of the failed test or migration, leaving the test database changes rolled back or discarded.
6. WHERE a property-based test is defined, THE property-based test SHALL execute at least 100 generated input iterations per run.

### Requirement 14: Phase 2 Gating on Grounded Model

**User Story:** As a project stakeholder, I want Phase 2 gated on a working Phase-1 model, so that frontier-LLM tokens are not spent critiquing noise.

#### Acceptance Criteria

1. WHILE the Grounded_Spatial_Model has not demonstrated Held_Out_Accuracy greater than 0.60 on a labelled held-out test subset of at least 200 samples, THE Spatial_Agent SHALL NOT begin Phase 2 Prime_Agent integration.
2. WHEN evaluating whether to begin Phase 2, THE Spatial_Agent SHALL verify the Held_Out_Accuracy condition directly by measuring accuracy on the labelled held-out test subset of at least 200 samples, rather than trusting a pre-computed demonstration flag, and SHALL permit Phase 2 Prime_Agent integration to begin only when that measured Held_Out_Accuracy is greater than 0.60.
3. IF the Grounding_Decision is Branch C, THEN THE Spatial_Agent SHALL NOT begin Phase 2 Prime_Agent integration and SHALL record the gating block as a documented Branch C outcome.
4. THE Prime_Agent SHALL be documented as an agentic self-improvement layer whose activation does not by itself change the Grounded_Spatial_Model Held_Out_Accuracy.

### Requirement 15: Prime Agent Adapter and Integration Modes

**User Story:** As a developer, I want Prime Agent integrated behind a thin adapter with defined modes, so that it remains an optional, swappable layer on top of the Phase-1 system.

#### Acceptance Criteria

1. THE Prime_Agent_Adapter SHALL wrap the external Prime_Agent harness as the sole boundary between the Spatial_Agent and Prime_Agent, such that no other Spatial_Agent component invokes Prime_Agent directly.
2. THE Prime_Agent_Adapter SHALL have exactly one of its integration modes active at any given time.
3. WHILE the answerer-and-critic mode is active, WHEN a spatial question is submitted, THE Prime_Agent_Adapter SHALL answer or critique the question using the Grounded_Spatial_Model as a callable tool.
4. WHILE the self-improvement mode is active, THE Prime_Agent_Adapter SHALL inspect Kadanes_Engine streaks and training-run history and propose improvements.
5. THE Prime_Agent_Adapter SHALL execute all agent-generated actions inside the Prime_Agent sandbox in every mode, and SHALL NOT allow direct mutation of resources outside the sandbox.
6. WHERE an agent action must affect an external resource (for example updating model weights or modifying training data), THE Prime_Agent_Adapter SHALL apply that effect only through a defined, allow-listed interface rather than by direct external mutation.
7. THE Prime_Agent_Adapter SHALL register skills as Python code executed inside the Prime_Agent persistent kernel.
8. IF a tool call or skill execution fails, THEN THE Prime_Agent_Adapter SHALL abort the current agent action, return an error indication, and preserve system state.

### Requirement 16: Prime Agent Budget, Fail-Closed, and Scoped Credentials

**User Story:** As an operator, I want the agentic layer bounded, isolated, and fail-safe, so that operational weight and security risk stay controlled.

#### Acceptance Criteria

1. THE Prime_Agent_Adapter SHALL enforce an operator-configured Agent_Budget that defines a maximum cumulative token count and a maximum cumulative compute-spend limit per operator-defined measurement window.
2. IF the frontier-LLM API or the Prime_Agent sandbox does not return a successful response within an operator-configured timeout (default 30 seconds) OR the Agent_Budget for the current measurement window is exhausted, THEN THE Prime_Agent_Adapter SHALL fail closed by halting all agent activity, and THE Phase-1 system SHALL continue operating without the agentic layer.
3. WHEN the Prime_Agent_Adapter fails closed, THE Prime_Agent_Adapter SHALL record an operator-visible event indicating the fail-closed trigger (dependency unavailability or budget exhaustion).
4. WHEN agent activity would cause cumulative token consumption or compute spend to exceed the configured Agent_Budget within the current measurement window, THE Prime_Agent_Adapter SHALL reject that activity before execution and retain the current window's consumption totals.
5. THE Prime_Agent_Adapter SHALL execute all agent-generated Python code inside the Prime_Agent sandbox runtime.
6. IF agent-generated Python code is submitted for execution outside the Prime_Agent sandbox runtime, THEN THE Prime_Agent_Adapter SHALL reject the execution.
7. THE Prime_Agent sandbox SHALL be provisioned with no production database write credentials, and SHALL access external resources only through a scoped API key restricted to agent-designated operations.
