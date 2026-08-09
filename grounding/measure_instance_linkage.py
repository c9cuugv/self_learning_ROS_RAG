"""Measure baseline (type-only) vs evidence-based instance-linkage coverage
and oracle agreement for easy-oe questions, then train/evaluate the grounded
model on the expanded strict-tier dataset.

Writes ``grounding_report_instance_linkage.md`` at the project root.

Non-circularity: the ground-truth answer is used ONLY to score oracle agreement
and to label the classifier — never to choose which instance a type resolves to.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict

from data.processor import ScenePose, SpatialSample, GroundingPayload, split_dataset
from grounding.exceptions import UngroundableSample
from grounding.geometry import oracle_answer
from grounding.instance_linkage import InstanceLinker, norm_type
from grounding.data_builder import (
    DEFAULT_ANNOS,
    DEFAULT_PARQUET,
    DEFAULT_TAR,
    UP_DIR,
    _iter_easy_oe_rows,
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_PATH = os.path.join(_PROJECT_ROOT, "grounding_report_instance_linkage.md")


def _pose_from_positions(obs, face, tgt) -> ScenePose:
    facing_dir = (face[0] - obs[0], face[1] - obs[1], face[2] - obs[2])
    return ScenePose(observer_pos=obs, facing_dir=facing_dir, up_dir=UP_DIR, target_pos=tgt)


def _agreement(poses_and_truth):
    """Return (resolved, evaluable, agree) where evaluable excludes
    forward-axis-undefined poses and agree counts oracle==truth."""
    resolved = len(poses_and_truth)
    evaluable = 0
    agree = 0
    for pose, truth in poses_and_truth:
        try:
            ans = oracle_answer(pose)
        except UngroundableSample:
            continue
        evaluable += 1
        if ans == truth:
            agree += 1
    return resolved, evaluable, agree


def main():
    parsed = list(_iter_easy_oe_rows(DEFAULT_PARQUET))
    total = len(parsed)
    print(f"Parsed {total} easy-oe questions")

    linker = InstanceLinker(DEFAULT_ANNOS, tar_zst_path=DEFAULT_TAR)
    needed = {(scene_id, traj) for _, _, _, scene_id, traj, *_ in parsed}
    print(f"Priming visibility summaries for {len(needed)} (scene,traj) pairs from tar...")
    n_loaded = linker.prime_from_tar(needed)
    print(f"  loaded {n_loaded} summaries from tar (others on disk / cached)")

    # ---- baseline: type-only, unambiguous single-instance scenes ----
    baseline = []          # (pose, truth)
    strict = []            # (pose, truth)
    relaxed = []           # (pose, truth)
    strict_samples = []    # SpatialSample for training

    for r, human, gpt, scene_id, traj, obs, face, tgt in parsed:
        insts = linker.scene_instances(scene_id)
        if not insts:
            continue

        # baseline type-only
        by_type = defaultdict(list)
        for i in insts:
            by_type[norm_type(i.object_type)].append(i)
        keys = (norm_type(obs), norm_type(face), norm_type(tgt))
        if all(len(by_type.get(k, [])) == 1 for k in keys):
            o = by_type[keys[0]][0].pos
            f = by_type[keys[1]][0].pos
            t = by_type[keys[2]][0].pos
            baseline.append((_pose_from_positions(o, f, t), gpt))

        # strict tier linkage
        oi = linker.resolve(scene_id, traj, obs, tier="strict")
        fi = linker.resolve(scene_id, traj, face, tier="strict")
        ti = linker.resolve(scene_id, traj, tgt, tier="strict")
        if oi and fi and ti:
            pose = _pose_from_positions(oi.pos, fi.pos, ti.pos)
            strict.append((pose, gpt))
            strict_samples.append(
                SpatialSample(
                    id=str(r.get("id")),
                    question=human,
                    answer=gpt,
                    observer_object=obs,
                    facing_object=face,
                    target_object=tgt,
                    question_type="obj_rel_direction_easy",
                    video_path=r.get("video", ""),
                    scene_id=scene_id,
                    grounding=GroundingPayload(branch="A_geometry", pose=pose, available=True),
                )
            )

        # relaxed tier linkage
        oir = linker.resolve(scene_id, traj, obs, tier="relaxed")
        fir = linker.resolve(scene_id, traj, face, tier="relaxed")
        tir = linker.resolve(scene_id, traj, tgt, tier="relaxed")
        if oir and fir and tir:
            relaxed.append((_pose_from_positions(oir.pos, fir.pos, tir.pos), gpt))

    b_res, b_eval, b_agree = _agreement(baseline)
    s_res, s_eval, s_agree = _agreement(strict)
    r_res, r_eval, r_agree = _agreement(relaxed)

    def pct(a, b):
        return f"{a/b:.4f}" if b else "n/a"

    print("\n=== Coverage & Oracle Agreement ===")
    print(f"baseline (type-only): resolved={b_res} eval={b_eval} agree={pct(b_agree,b_eval)}")
    print(f"strict linkage:       resolved={s_res} eval={s_eval} agree={pct(s_agree,s_eval)}")
    print(f"relaxed linkage:      resolved={r_res} eval={r_eval} agree={pct(r_agree,r_eval)}")

    # ---- train / evaluate the grounded model on strict tier (80/10/10) ----
    from grounding.feature_extractor import GroundedFeatureExtractor
    from models.grounded_model import GroundedSpatialModel

    train_s, val_s, test_s = split_dataset(strict_samples, seed=42)
    extractor = GroundedFeatureExtractor(branch="A_geometry")
    model = GroundedSpatialModel(extractor, classifier_type="mlp")
    train_metrics = model.train(train_s, val_samples=val_s)
    test_metrics = model.evaluate(test_s)
    held_out = test_metrics["accuracy"]
    print("\n=== Grounded model (strict tier, MLP) ===")
    print(f"train n={train_metrics['train_samples']} acc={train_metrics['train_accuracy']:.4f}")
    print(f"val   acc={train_metrics.get('val_accuracy'):.4f}")
    print(f"test  n={test_metrics['samples']} held-out acc={held_out:.4f}")

    _write_report(
        total, len(needed), n_loaded,
        (b_res, b_eval, b_agree),
        (s_res, s_eval, s_agree),
        (r_res, r_eval, r_agree),
        strict_samples, train_s, val_s, test_s,
        train_metrics, test_metrics,
    )
    print(f"\nWrote {REPORT_PATH}")


def _write_report(total, n_pairs, n_loaded, base, strict, relaxed,
                  strict_samples, train_s, val_s, test_s, train_metrics, test_metrics):
    b_res, b_eval, b_agree = base
    s_res, s_eval, s_agree = strict
    r_res, r_eval, r_agree = relaxed

    def rate(a, b):
        return f"{a/b:.4f}" if b else "n/a"

    lines = []
    lines.append("# Grounding Report — Evidence-Based Instance Linkage (Branch A follow-up)\n")
    lines.append(
        "Follow-up to `grounding_report.md`. Raises Branch A coverage beyond the "
        "1,193 unambiguous single-instance samples by resolving the specific "
        "object *instance* named by each question using the **visibility signal** "
        "in `offline_annos__{traj}.jsonl` (an independent signal recorded by the "
        "SIMS-V generator), never the ground-truth answer.\n"
    )
    lines.append("## Method\n")
    lines.append(
        "For each `obj_rel_direction_easy` / open-ended question:\n\n"
        "1. Collect every object instance (incl. nested `children`) from "
        "`house_spec.json` as `{id, objectType, x, z}`.\n"
        "2. Aggregate per-instance visibility from `offline_annos__{traj}.jsonl` "
        "(traj from the video path): `ever_visible = any(visible==true or "
        "pct_pixels>=0.01)`, plus `max_pct_pixels`. Instance ids are joined "
        "directly (with `___N` decomposition suffixes merged).\n"
        "3. For each question object type T, candidates = instances whose "
        "normalized objectType == T, restricted to ever-visible instances.\n"
        "   - **strict tier**: resolve iff exactly ONE visible candidate.\n"
        "   - **relaxed tier**: if >1 visible, pick the max-`pct_pixels` instance.\n"
        "4. Oracle unchanged from `grounding/geometry.py` "
        "(`right = cross(up, forward)`; `lateral<0 => left`).\n\n"
        "**Non-circularity:** the resolver never receives the gpt answer; instance "
        "choice depends only on positions and visibility.\n"
    )
    lines.append("## Data footprint\n")
    lines.append(
        f"- easy-oe questions: {total}\n"
        f"- distinct (scene, traj) pairs: {n_pairs}\n"
        f"- visibility summaries streamed from `annos_shard_000.tar.zst`: {n_loaded} "
        "(remaining read from already-extracted on-disk files). Raw per-frame "
        "records are aggregated into compact summaries in memory and never "
        "written to disk.\n"
    )
    lines.append("## Results — coverage & oracle agreement\n")
    lines.append("| Tier | Resolved (of %d) | Coverage | Oracle-evaluable | Agreement |" % total)
    lines.append("|---|---|---|---|---|")
    lines.append(f"| baseline (type-only) | {b_res} | {rate(b_res,total)} | {b_eval} | {rate(b_agree,b_eval)} |")
    lines.append(f"| **instance-linkage strict** | **{s_res}** | **{rate(s_res,total)}** | {s_eval} | **{rate(s_agree,s_eval)}** |")
    lines.append(f"| instance-linkage relaxed | {r_res} | {rate(r_res,total)} | {r_eval} | {rate(r_agree,r_eval)} |")
    lines.append("")
    gain = s_res - b_res
    lines.append(
        f"Instance linkage (strict) resolves **{s_res}** of {total} easy-oe "
        f"questions — a gain of **{gain}** over the {b_res} type-only baseline "
        f"({rate(s_res, total)} vs {rate(b_res, total)} coverage). Strict-tier "
        f"oracle agreement is **{rate(s_agree, s_eval)}**, "
        + ("meeting" if (s_eval and s_agree / s_eval >= 0.95) else "below")
        + " the >=0.95 validity bar.\n"
    )
    lines.append("## Grounded model on the expanded strict-tier dataset (80/10/10)\n")
    lines.append(
        f"- dataset: {len(strict_samples)} strict-tier samples "
        f"(train={len(train_s)}, val={len(val_s)}, test={len(test_s)})\n"
        f"- classifier: MLP over geometry features\n"
        f"- train accuracy: {train_metrics['train_accuracy']:.4f} "
        f"(n={train_metrics['train_samples']})\n"
        f"- val accuracy: {train_metrics.get('val_accuracy', float('nan')):.4f}\n"
        f"- **held-out (test) accuracy: {test_metrics['accuracy']:.4f}** "
        f"(n={test_metrics['samples']})\n"
    )
    ok = test_metrics["accuracy"] > 0.60
    lines.append(
        ("Held-out accuracy exceeds the 0.60 grounding gate on a much larger n — "
         "instance linkage is validated." if ok else
         "Held-out accuracy does NOT exceed the 0.60 gate.")
        + "\n"
    )
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
