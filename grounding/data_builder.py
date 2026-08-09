"""Load real SIMS-VSI data into Branch A grounded ``SpatialSample`` objects.

Reuses the proven parsing/normalization logic from the data-availability spike
(``data/simsvsi/spike_branch_a.py``): parse the observer/facing/target object
phrases, resolve each to a 3D position in the scene's ``house_spec.json``, and
attach a Branch A :class:`GroundingPayload` with a :class:`ScenePose`.

Restricted to UNAMBIGUOUS single-instance samples (each of the three object
types resolves to exactly one instance in the scene), matching the spike's
~1,193 clean samples at ~97.9% oracle agreement.

The ~11k/12.25k easy questions referencing an object type with multiple
instances are now handled by :func:`build_branch_a_samples_linked`, which uses
evidence-based instance linkage (``grounding/instance_linkage.py``) to recover
the referenced instance from the ``offline_annos`` visibility signal. This
type-only path is kept as a fallback/option. See grounding_report.md and
grounding_report_instance_linkage.md.
"""

import json
import os
import re
from typing import Optional

from data.processor import GroundingPayload, ScenePose, SpatialSample
from grounding.instance_linkage import InstanceLinker

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
_SIMSVSI = os.path.join(_PROJECT_ROOT, "data", "simsvsi")
DEFAULT_ANNOS = os.path.join(_SIMSVSI, "annos", "data", "annos")
DEFAULT_PARQUET = os.path.join(_SIMSVSI, "sims_vsi_200k.parquet")
DEFAULT_TAR = os.path.join(_SIMSVSI, "annos_shard_000.tar.zst")

_QRE = re.compile(
    r"standing by the (.+?) and facing the (.+?), is the (.+?) to the left or the right",
    re.IGNORECASE,
)

UP_DIR = (0.0, 1.0, 0.0)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _scene_from_video(video: str) -> Optional[str]:
    m = re.search(r"/videos/([^/]+)/", video or "")
    return m.group(1) if m else None


def _traj_from_video(video: str) -> Optional[str]:
    m = re.search(r"raw_navigation_camera__(\d+)\.mp4", video or "")
    return m.group(1) if m else None


def _load_scene_objects(scene_id: str, annos_dir: str) -> Optional[dict]:
    """Map normalized objectType -> list of (x, y, z) positions (incl. children)."""
    path = os.path.join(annos_dir, scene_id, "house_spec.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        spec = json.load(f)
    by_type: dict[str, list[tuple[float, float, float]]] = {}

    def walk(objs):
        for o in objs:
            if "objectType" in o and isinstance(o.get("position"), dict):
                p = o["position"]
                by_type.setdefault(_norm(o["objectType"]), []).append(
                    (float(p["x"]), float(p.get("y", 0.0)), float(p["z"]))
                )
            for c in (o.get("children") or []):
                walk([c])

    walk(spec.get("objects", []))
    return by_type


def build_branch_a_samples(
    parquet_path: str = DEFAULT_PARQUET,
    annos_dir: str = DEFAULT_ANNOS,
    limit: Optional[int] = None,
) -> list[SpatialSample]:
    """Build unambiguous Branch A grounded samples from real SIMS-VSI data.

    Returns a list of :class:`SpatialSample`, each with a non-empty ``scene_id``
    and a Branch A :class:`GroundingPayload` carrying a valid :class:`ScenePose`.
    """
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    scene_cache: dict[str, Optional[dict]] = {}
    samples: list[SpatialSample] = []

    for r in rows:
        if r.get("question_type") != "obj_rel_direction_easy" or r.get("fmt") != "oe":
            continue
        conv = r.get("conversations") or []
        human = next((t["value"] for t in conv if t.get("from") == "human"), "")
        gpt = next((t["value"] for t in conv if t.get("from") == "gpt"), "").strip().lower()
        if gpt not in ("left", "right"):
            continue
        m = _QRE.search(human)
        if not m:
            continue
        obs, face, tgt = _norm(m.group(1)), _norm(m.group(2)), _norm(m.group(3))

        scene_id = _scene_from_video(r.get("video", ""))
        if not scene_id:
            continue
        if scene_id not in scene_cache:
            scene_cache[scene_id] = _load_scene_objects(scene_id, annos_dir)
        objs = scene_cache[scene_id]
        if objs is None:
            continue
        # unambiguous: each object type resolves to exactly one instance
        if any(k not in objs or len(objs[k]) != 1 for k in (obs, face, tgt)):
            continue

        observer_pos = objs[obs][0]
        facing_pos = objs[face][0]
        target_pos = objs[tgt][0]
        facing_dir = (
            facing_pos[0] - observer_pos[0],
            facing_pos[1] - observer_pos[1],
            facing_pos[2] - observer_pos[2],
        )

        pose = ScenePose(
            observer_pos=observer_pos,
            facing_dir=facing_dir,
            up_dir=UP_DIR,
            target_pos=target_pos,
        )
        sample = SpatialSample(
            id=str(r.get("id", f"sims_vsi__{len(samples)}")),
            question=human,
            answer=gpt,
            observer_object=m.group(1).strip().lower(),
            facing_object=m.group(2).strip().lower(),
            target_object=m.group(3).strip().lower(),
            question_type=r.get("question_type", "obj_rel_direction_easy"),
            video_path=r.get("video", ""),
            source_file=r.get("source_file", ""),
            scene_id=scene_id,
            grounding=GroundingPayload(branch="A_geometry", pose=pose, available=True),
        )
        samples.append(sample)
        if limit is not None and len(samples) >= limit:
            break

    return samples


def _iter_easy_oe_rows(parquet_path: str):
    """Yield parsed ``(row, human, gpt, scene_id, traj, obs, face, tgt)`` tuples
    for every parseable easy-oe question. ``gpt`` (the answer) is returned for
    measurement/labelling only — it is NEVER used to choose an instance.
    """
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    for r in rows:
        if r.get("question_type") != "obj_rel_direction_easy" or r.get("fmt") != "oe":
            continue
        conv = r.get("conversations") or []
        human = next((t["value"] for t in conv if t.get("from") == "human"), "")
        gpt = next((t["value"] for t in conv if t.get("from") == "gpt"), "").strip().lower()
        if gpt not in ("left", "right"):
            continue
        m = _QRE.search(human)
        if not m:
            continue
        scene_id = _scene_from_video(r.get("video", ""))
        traj = _traj_from_video(r.get("video", ""))
        if not scene_id or traj is None:
            continue
        yield (
            r,
            human,
            gpt,
            scene_id,
            traj,
            m.group(1).strip().lower(),
            m.group(2).strip().lower(),
            m.group(3).strip().lower(),
        )


def build_branch_a_samples_linked(
    parquet_path: str = DEFAULT_PARQUET,
    annos_dir: str = DEFAULT_ANNOS,
    tar_zst_path: Optional[str] = DEFAULT_TAR,
    tier: str = "strict",
    limit: Optional[int] = None,
    linker: Optional[InstanceLinker] = None,
) -> list[SpatialSample]:
    """Build Branch A grounded samples using evidence-based instance linkage.

    Unlike :func:`build_branch_a_samples` (type-only, unambiguous scenes only),
    this resolves each of the three object types (observer / facing / target) to
    a specific scene *instance* via the visibility signal in ``offline_annos``.
    A sample is built only when all three types resolve at the requested ``tier``
    (``"strict"`` = exactly-one-visible; ``"relaxed"`` = most-visible tiebreak).

    Instance selection never uses the ground-truth answer (non-circular).
    """
    parsed = list(_iter_easy_oe_rows(parquet_path))

    if linker is None:
        linker = InstanceLinker(annos_dir, tar_zst_path=tar_zst_path)

    # Bulk-prime visibility summaries for all needed (scene, traj) pairs.
    needed = {(scene_id, traj) for _, _, _, scene_id, traj, *_ in parsed}
    linker.prime_from_tar(needed)

    samples: list[SpatialSample] = []
    for r, human, gpt, scene_id, traj, obs, face, tgt in parsed:
        obs_inst = linker.resolve(scene_id, traj, obs, tier=tier)
        face_inst = linker.resolve(scene_id, traj, face, tier=tier)
        tgt_inst = linker.resolve(scene_id, traj, tgt, tier=tier)
        if obs_inst is None or face_inst is None or tgt_inst is None:
            continue

        facing_dir = (
            face_inst.x - obs_inst.x,
            face_inst.y - obs_inst.y,
            face_inst.z - obs_inst.z,
        )
        pose = ScenePose(
            observer_pos=obs_inst.pos,
            facing_dir=facing_dir,
            up_dir=UP_DIR,
            target_pos=tgt_inst.pos,
        )
        sample = SpatialSample(
            id=str(r.get("id", f"sims_vsi__{len(samples)}")),
            question=human,
            answer=gpt,
            observer_object=obs,
            facing_object=face,
            target_object=tgt,
            question_type=r.get("question_type", "obj_rel_direction_easy"),
            video_path=r.get("video", ""),
            source_file=r.get("source_file", ""),
            scene_id=scene_id,
            grounding=GroundingPayload(branch="A_geometry", pose=pose, available=True),
        )
        samples.append(sample)
        if limit is not None and len(samples) >= limit:
            break

    return samples


if __name__ == "__main__":
    built = build_branch_a_samples()
    print(f"Built {len(built)} unambiguous (type-only) Branch A samples")
    linked = build_branch_a_samples_linked(tier="strict")
    print(f"Built {len(linked)} instance-linked (strict) Branch A samples")
    if linked:
        s = linked[0]
        print(f"  example id={s.id} scene={s.scene_id} answer={s.answer}")
