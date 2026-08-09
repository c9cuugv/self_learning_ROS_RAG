"""Evidence-based instance linkage for Branch A grounding.

Questions name object *types* ("the dining table"), not *instances*
(``DiningTable|7|1``). When a scene has more than one instance of a type,
type-only matching is ambiguous (11,057 of 12,250 easy-oe questions). This
module resolves the correct instance using an **independent** visibility signal
recorded by the SIMS-V generator, never the ground-truth left/right answer.

Signal
------
The per-frame ``offline_annos__{traj}.jsonl`` for a trajectory lists every
object *instance* that the navigation camera saw, keyed by instance id (e.g.
``DiningTable|7|1``). Each entry carries ``object_type``, ``visible`` (bool),
``pct_pixels`` and ``distance``. The SIMS-V question generator selected objects
using visibility thresholds, so the instance referenced by a question is one
that was actually visible during that trajectory.

Method (per (scene, traj))
--------------------------
1. From ``house_spec.json`` collect every object instance (including nested
   ``children``) as ``SceneInstance{id, object_type, x, y, z}``.
2. From ``offline_annos__{traj}.jsonl`` aggregate, per instance id, whether it
   was *ever visible* (``visible == true`` OR ``pct_pixels >= pct_threshold``)
   and its ``max_pct_pixels``.
3. For a question object type ``T``: candidates = house_spec instances whose
   normalized ``object_type == T``, restricted to those ever visible in the
   trajectory (joined by instance id).
   - **strict tier**: resolve iff exactly ONE visible candidate remains.
   - **relaxed tier**: if >1 visible, pick the max ``pct_pixels`` instance
     (lower-confidence; measured separately).

Non-circularity guarantee
-------------------------
No function in this module accepts or inspects the ground-truth answer. Instance
choice depends only on scene geometry (positions) and the visibility signal.
"""

import json
import os
import re
import subprocess
import tarfile
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional


# ---------------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------------
def norm_type(s: str) -> str:
    """Normalize an object-type string for comparison (drop non-alphanumerics)."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _base_id(key: str) -> str:
    """Strip the ``___N`` decomposition suffix offline_annos appends to some keys.

    e.g. ``Dresser|2|1___0`` and ``television|7|0|0___1`` refer to the same
    house_spec instance ids ``Dresser|2|1`` / ``television|7|0|0``.
    """
    return key.split("___", 1)[0]


# ---------------------------------------------------------------------------
# data structures
# ---------------------------------------------------------------------------
@dataclass
class SceneInstance:
    """A single object instance from house_spec.json."""
    id: str
    object_type: str
    x: float
    y: float
    z: float

    @property
    def pos(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass
class InstanceVisibility:
    """Aggregated visibility of one instance id across a trajectory's frames."""
    object_type: str
    ever_visible: bool
    max_pct: float


# ---------------------------------------------------------------------------
# house_spec loading
# ---------------------------------------------------------------------------
def load_scene_instances(house_spec: dict) -> list[SceneInstance]:
    """Collect every positioned instance (including nested children)."""
    instances: list[SceneInstance] = []

    def walk(objs):
        for o in objs or []:
            oid = o.get("id")
            pos = o.get("position")
            if oid and isinstance(pos, dict) and "x" in pos and "z" in pos:
                instances.append(
                    SceneInstance(
                        id=oid,
                        object_type=o.get("objectType", ""),
                        x=float(pos["x"]),
                        y=float(pos.get("y", 0.0)),
                        z=float(pos["z"]),
                    )
                )
            walk(o.get("children") or [])

    walk(house_spec.get("objects", []))
    return instances


# ---------------------------------------------------------------------------
# offline_annos visibility summary
# ---------------------------------------------------------------------------
_DECODER = json.JSONDecoder()


def iter_json_records(data) -> Iterator[dict]:
    """Yield JSON objects from a text/bytes blob of concatenated JSON values.

    Robust to both compact JSON-lines (one object per line) and pretty-printed
    concatenated objects (some SIMS-VSI ``offline_annos`` files, e.g. scene
    000000, span many physical lines per record). Uses ``raw_decode`` to walk
    object boundaries regardless of internal whitespace/newlines.
    """
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    idx = 0
    n = len(data)
    while idx < n:
        while idx < n and data[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, end = _DECODER.raw_decode(data, idx)
        yield obj
        idx = end


def iter_jsonl(source) -> Iterator[dict]:
    """Yield parsed JSON records from a path or an iterable of lines/bytes."""
    if isinstance(source, str) and os.path.exists(source):
        with open(source, "rb") as f:
            yield from iter_json_records(f.read())
        return
    if isinstance(source, (str, bytes)):
        yield from iter_json_records(source)
        return
    # iterable of lines (bytes or str): join and decode robustly
    parts = []
    for line in source:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        parts.append(line)
    yield from iter_json_records("\n".join(parts))


def build_visibility_summary(
    records: Iterable[dict], pct_threshold: float = 0.01
) -> dict[str, InstanceVisibility]:
    """Aggregate per-instance visibility over a trajectory's frame records.

    ``ever_visible`` is True if any frame reported ``visible == true`` or
    ``pct_pixels >= pct_threshold``. Keys are base instance ids (``___N``
    decomposition suffixes are merged).
    """
    summary: dict[str, InstanceVisibility] = {}
    for rec in records:
        objs = rec.get("objects") or {}
        for key, v in objs.items():
            base = _base_id(key)
            pct = float(v.get("pct_pixels", 0.0) or 0.0)
            vis = bool(v.get("visible")) or (pct >= pct_threshold)
            ent = summary.get(base)
            if ent is None:
                summary[base] = InstanceVisibility(
                    object_type=v.get("object_type", ""),
                    ever_visible=vis,
                    max_pct=pct,
                )
            else:
                ent.ever_visible = ent.ever_visible or vis
                ent.max_pct = max(ent.max_pct, pct)
                if not ent.object_type and v.get("object_type"):
                    ent.object_type = v.get("object_type")
    return summary


def _lookup_visibility(
    summary: dict[str, InstanceVisibility], inst_id: str
) -> Optional[InstanceVisibility]:
    """Join an instance id to its visibility record (exact, then case-insensitive)."""
    ent = summary.get(inst_id)
    if ent is not None:
        return ent
    lower = inst_id.lower()
    for k, v in summary.items():
        if k.lower() == lower:
            return v
    return None


# ---------------------------------------------------------------------------
# the resolver
# ---------------------------------------------------------------------------
def resolve_instance(
    instances: list[SceneInstance],
    summary: dict[str, InstanceVisibility],
    object_type: str,
    tier: str = "strict",
    pct_threshold: float = 0.01,
) -> Optional[SceneInstance]:
    """Resolve a question object *type* to a single scene *instance*.

    Returns the resolved :class:`SceneInstance`, or ``None`` when the type is
    unknown or cannot be disambiguated at the requested tier.

    - ``tier="strict"``: resolve iff exactly one ever-visible candidate.
    - ``tier="relaxed"``: if >1 visible, pick the most-visible (max pct_pixels).

    This function never receives the ground-truth answer (non-circular).
    """
    nt = norm_type(object_type)
    candidates = [i for i in instances if norm_type(i.object_type) == nt]
    if not candidates:
        return None  # unknown type in this scene

    visible: list[tuple[SceneInstance, InstanceVisibility]] = []
    for inst in candidates:
        v = _lookup_visibility(summary, inst.id)
        if v is not None and v.ever_visible:
            visible.append((inst, v))

    if len(visible) == 1:
        return visible[0][0]

    if tier == "relaxed" and len(visible) > 1:
        # lower-confidence tier: most-visible instance wins the tie
        best = max(visible, key=lambda t: t[1].max_pct)
        return best[0]

    # strict tier with 0 or >1 visible candidates => unresolved
    return None


# ---------------------------------------------------------------------------
# streaming loader (avoid extracting GBs to disk)
# ---------------------------------------------------------------------------
_OFFLINE_RE = re.compile(r"annos/([^/]+)/offline_annos__(\d+)\.jsonl$")


def stream_visibility_summaries(
    tar_zst_path: str,
    needed_pairs: set[tuple[str, str]],
    pct_threshold: float = 0.01,
) -> dict[tuple[str, str], dict[str, InstanceVisibility]]:
    """Stream ``annos_shard_*.tar.zst`` once, returning visibility summaries.

    Only the ``offline_annos`` members for ``needed_pairs`` ``{(scene, traj)}``
    are read; raw frames are aggregated into compact summaries in memory (raw
    frame records are never retained), so this stays within a small footprint.
    """
    out: dict[tuple[str, str], dict[str, InstanceVisibility]] = {}
    remaining = set(needed_pairs)
    if not remaining:
        return out

    proc = subprocess.Popen(
        ["zstd", "-d", "-T0", "-c", tar_zst_path], stdout=subprocess.PIPE
    )
    try:
        tf = tarfile.open(fileobj=proc.stdout, mode="r|")
        for member in tf:
            if not member.isfile():
                continue
            m = _OFFLINE_RE.search(member.name)
            if not m:
                continue
            pair = (m.group(1), m.group(2))
            if pair not in remaining:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            # Read the member fully then split lines: line-by-line iteration
            # over a streaming-tar file object is unreliable across chunk
            # boundaries. Each summary is compact; raw bytes are not retained.
            data = fobj.read()
            out[pair] = build_visibility_summary(
                iter_json_records(data), pct_threshold=pct_threshold
            )
            remaining.discard(pair)
            if not remaining:
                break
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    return out

# ---------------------------------------------------------------------------
# high-level linker: scene_id + traj + object type -> position
# ---------------------------------------------------------------------------
class InstanceLinker:
    """Resolve (scene_id, traj, object_type) to an instance position.

    Loads ``house_spec.json`` from ``annos_dir`` on demand and caches scene
    instances. Visibility summaries are loaded from on-disk
    ``offline_annos__{traj}.jsonl`` files when present, or bulk-primed from the
    ``annos_shard_*.tar.zst`` archive via :meth:`prime_from_tar` to avoid
    extracting gigabytes to disk.
    """

    def __init__(
        self,
        annos_dir: str,
        tar_zst_path: Optional[str] = None,
        pct_threshold: float = 0.01,
    ):
        self.annos_dir = annos_dir
        self.tar_zst_path = tar_zst_path
        self.pct_threshold = pct_threshold
        self._instances: dict[str, Optional[list[SceneInstance]]] = {}
        self._summaries: dict[tuple[str, str], Optional[dict[str, InstanceVisibility]]] = {}

    # -- house_spec instances -------------------------------------------------
    def scene_instances(self, scene_id: str) -> Optional[list[SceneInstance]]:
        if scene_id in self._instances:
            return self._instances[scene_id]
        path = os.path.join(self.annos_dir, scene_id, "house_spec.json")
        if not os.path.exists(path):
            self._instances[scene_id] = None
            return None
        with open(path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        insts = load_scene_instances(spec)
        self._instances[scene_id] = insts
        return insts

    # -- visibility summaries -------------------------------------------------
    def visibility(self, scene_id: str, traj: str) -> Optional[dict[str, InstanceVisibility]]:
        key = (scene_id, str(traj))
        if key in self._summaries:
            return self._summaries[key]
        path = os.path.join(
            self.annos_dir, scene_id, f"offline_annos__{traj}.jsonl"
        )
        if os.path.exists(path):
            summary = build_visibility_summary(
                iter_jsonl(path), pct_threshold=self.pct_threshold
            )
            self._summaries[key] = summary
            return summary
        self._summaries[key] = None
        return None

    def prime_from_tar(self, needed_pairs: set[tuple[str, str]]) -> int:
        """Bulk-load visibility summaries for pairs not already cached/on disk.

        Streams the tar once. Returns the number of pairs newly loaded.
        """
        if not self.tar_zst_path:
            return 0
        missing = set()
        for scene_id, traj in needed_pairs:
            key = (scene_id, str(traj))
            if key in self._summaries and self._summaries[key] is not None:
                continue
            on_disk = os.path.join(
                self.annos_dir, scene_id, f"offline_annos__{traj}.jsonl"
            )
            if os.path.exists(on_disk):
                continue
            missing.add(key)
        if not missing:
            return 0
        loaded = stream_visibility_summaries(
            self.tar_zst_path, missing, pct_threshold=self.pct_threshold
        )
        self._summaries.update(loaded)
        return len(loaded)

    # -- resolution -----------------------------------------------------------
    def resolve(
        self,
        scene_id: str,
        traj: str,
        object_type: str,
        tier: str = "strict",
    ) -> Optional[SceneInstance]:
        """Return the resolved :class:`SceneInstance` or ``None``."""
        insts = self.scene_instances(scene_id)
        if not insts:
            return None
        summary = self.visibility(scene_id, traj)
        if summary is None:
            return None
        return resolve_instance(
            insts, summary, object_type, tier=tier, pct_threshold=self.pct_threshold
        )

    def resolve_pos(
        self, scene_id: str, traj: str, object_type: str, tier: str = "strict"
    ) -> Optional[tuple[float, float, float]]:
        """Return the resolved instance position ``(x, y, z)`` or ``None``."""
        inst = self.resolve(scene_id, traj, object_type, tier=tier)
        return inst.pos if inst is not None else None
