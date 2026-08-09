# Grounding Report — Evidence-Based Instance Linkage (Branch A follow-up)

Follow-up to `grounding_report.md`. Raises Branch A coverage beyond the 1,193 unambiguous single-instance samples by resolving the specific object *instance* named by each question using the **visibility signal** in `offline_annos__{traj}.jsonl` (an independent signal recorded by the SIMS-V generator), never the ground-truth answer.

## Method

For each `obj_rel_direction_easy` / open-ended question:

1. Collect every object instance (incl. nested `children`) from `house_spec.json` as `{id, objectType, x, z}`.
2. Aggregate per-instance visibility from `offline_annos__{traj}.jsonl` (traj from the video path): `ever_visible = any(visible==true or pct_pixels>=0.01)`, plus `max_pct_pixels`. Instance ids are joined directly (with `___N` decomposition suffixes merged).
3. For each question object type T, candidates = instances whose normalized objectType == T, restricted to ever-visible instances.
   - **strict tier**: resolve iff exactly ONE visible candidate.
   - **relaxed tier**: if >1 visible, pick the max-`pct_pixels` instance.
4. Oracle unchanged from `grounding/geometry.py` (`right = cross(up, forward)`; `lateral<0 => left`).

**Non-circularity:** the resolver never receives the gpt answer; instance choice depends only on positions and visibility.

## Data footprint

- easy-oe questions: 12250
- distinct (scene, traj) pairs: 2485
- visibility summaries streamed from `annos_shard_000.tar.zst`: 2469 (remaining read from already-extracted on-disk files). Raw per-frame records are aggregated into compact summaries in memory and never written to disk.

## Results — coverage & oracle agreement

| Tier | Resolved (of 12250) | Coverage | Oracle-evaluable | Agreement |
|---|---|---|---|---|
| baseline (type-only) | 1193 | 0.0974 | 1166 | 0.9906 |
| **instance-linkage strict** | **1550** | **0.1265** | 1505 | **0.9900** |
| instance-linkage relaxed | 3004 | 0.2452 | 2934 | 0.9870 |

Instance linkage (strict) resolves **1550** of 12250 easy-oe questions — a gain of **357** over the 1193 type-only baseline (0.1265 vs 0.0974 coverage). Strict-tier oracle agreement is **0.9900**, meeting the >=0.95 validity bar.

## Grounded model on the expanded strict-tier dataset (80/10/10)

- dataset: 1550 strict-tier samples (train=1240, val=155, test=155)
- classifier: MLP over geometry features
- train accuracy: 0.9884 (n=1204)
- val accuracy: 0.9934
- **held-out (test) accuracy: 1.0000** (n=150)

Held-out accuracy exceeds the 0.60 grounding gate on a much larger n — instance linkage is validated.

