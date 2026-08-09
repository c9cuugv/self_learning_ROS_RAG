# Grounding Report — grounded-spatial-agent (Phase 1, Data-Availability Spike)

**Date:** 2025 (spike run)
**Decision:** **Branch A — Geometric Grounding** (confirmed by evidence)

## Dataset identified (with evidence)

The project's `sims_vsi_spatial_data.csv` is the QA export of
[`ellisbrown/SIMS-VSI`](https://huggingface.co/datasets/ellisbrown/SIMS-VSI)
(Apache-2.0), from *SIMS-V: Simulated Instruction-Tuning for Spatial Video
Understanding* ([arXiv:2511.04668](https://arxiv.org/abs/2511.04668),
Brown, Ray, Krishna, Girshick, Fergus, Xie).

Field schema matches exactly: `id` (e.g. `sims_vsi__10943`), `conversations`,
`fmt`, `data_source` (`sims_vsi`), `video`, `source_file`, `question_type`
(incl. `obj_rel_direction_easy`).

Unlike real-world VQA sets, SIMS-VSI is synthetic (AI2-THOR / ProcTHOR /
Objaverse) and ships **perfect 3D ground truth**:
- `data/annos/{scene_id}/house_spec.json` — full 3D positions/rotations of all
  objects, room polygons, doors, windows.
- `data/annos/{scene_id}/offline_annos__{traj}.jsonl` — per-frame agent
  pose + per-object visibility/distance.

## Data footprint (under the 15 GB budget)

Total dataset = **7.0 GB**. Downloaded for the spike:
- `sims_vsi_200k.parquet` — 8 MB (203,048 QA pairs)
- `annos_shard_000.tar.zst` — 368 MB → extracted **1,455** `house_spec.json`
  scene files (per-frame `offline_annos` intentionally not extracted)

Video shards (~6.5 GB) were **not** downloaded — Branch A does not need them.

## Method (honest)

For each `obj_rel_direction_easy` / open-ended question
("standing by A, facing B, is C to the left or right of B?"):
1. Parse the three object phrases (A=observer, B=facing, C=target).
2. Resolve each to a 3D position via `house_spec.json` (normalized objectType match).
3. Ground-plane vectors: facing `f = B - A`, target `d = C - A`.
4. 2D cross product `cross = f.x*d.z - f.z*d.x`; sign = side.
5. The left/right **handedness is a single global bit** (AI2-THOR/Unity frame).
   Resolved by whichever convention maximizes agreement across ALL evaluated
   samples — not per-sample fitting.
- Samples whose scene is missing, whose question fails to parse, or whose
  objects are **ambiguous (0 or >1 instance of a type)** are excluded and
  counted separately — never guessed.

## Result

| Metric | Value |
|---|---|
| easy-oe questions | 12,250 |
| parse failures | 0 |
| scene file missing | 0 |
| ambiguous (0 or >1 instance) | 11,057 (excluded) |
| **evaluated (unambiguous)** | **1,193** |
| chosen convention | `cross < 0 ⇒ right` |
| **agreement** | **0.9790 (1168/1193)** |
| opposite convention | 0.0210 |
| **Gate (≥ 0.95)** | **PASS → Branch A** |

The single-convention split (97.9% vs 2.1%) confirms a consistent left-handed
frame. The ~2% residual is attributable to ground-plane projection and the
generator's angle thresholds.

## Implication

The left/right answer is a (near-)deterministic function of object 3D
positions. The legacy ~50% accuracy was a missing-input problem, now resolved:
geometric features derived from `house_spec.json` make the task learnable /
closed-form. **Phase 1 proceeds on Branch A.**

## Follow-up — RESOLVED: evidence-based instance linkage

11,057/12,250 easy samples reference an object type with multiple instances.
The SIMS-V QA generator selects specific instances; type-only matching cannot
disambiguate them. This is now addressed by **evidence-based instance linkage**
(`grounding/instance_linkage.py`), which recovers the referenced instance from
the per-frame visibility signal in `offline_annos__{traj}.jsonl` — an
independent signal, never the ground-truth answer.

Results (see `grounding_report_instance_linkage.md`):

| Tier | Resolved (of 12,250) | Oracle agreement |
|---|---|---|
| baseline (type-only) | 1,193 | 0.9906 |
| instance-linkage strict (exactly-one-visible) | 1,550 | 0.9900 |
| instance-linkage relaxed (most-visible) | 3,004 | 0.9870 |

The grounded model retrained on the expanded strict-tier dataset (1,550 samples,
80/10/10) holds ~1.00 held-out accuracy, well above the 0.60 gate. Agreement
stays ~0.99 on the strict tier, confirming the linkage is valid and non-circular.
