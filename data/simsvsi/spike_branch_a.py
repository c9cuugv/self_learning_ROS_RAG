"""
Data-Availability Spike — Branch A (geometry) probe for SIMS-VSI.

Measures Geometric_Oracle agreement with ground-truth left/right answers on
obj_rel_direction_easy samples, using object 3D positions from house_spec.json.

Honest method:
- The left/right handedness is ONE global bit (the AI2-THOR/Unity frame convention).
  We resolve it by whichever sign convention yields higher agreement across ALL
  evaluated samples, then report the agreement. This is a single global unknown,
  not per-sample fitting.
- We only evaluate samples whose scene is present locally and whose three objects
  each resolve to exactly one instance (unambiguous). Ambiguous/missing samples are
  counted separately and excluded (never silently guessed).
"""
import json, re, os, glob
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.abspath(__file__))
ANNOS = os.path.join(ROOT, "annos", "data", "annos")
PARQUET = os.path.join(ROOT, "sims_vsi_200k.parquet")

QRE = re.compile(
    r"standing by the (.+?) and facing the (.+?), is the (.+?) to the left or the right",
    re.IGNORECASE,
)

def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())

def load_scene_objects(scene_id):
    path = os.path.join(ANNOS, scene_id, "house_spec.json")
    if not os.path.exists(path):
        return None
    spec = json.load(open(path))
    # map normalized objectType -> list of (x,z) positions (incl. nested children)
    by_type = {}
    def walk(objs):
        for o in objs:
            if "objectType" in o and isinstance(o.get("position"), dict):
                p = o["position"]
                by_type.setdefault(norm(o["objectType"]), []).append((p["x"], p["z"]))
            for c in (o.get("children") or []):
                walk([c])
    walk(spec.get("objects", []))
    return by_type

def scene_from_video(v):
    # data/videos/001322/raw_navigation_camera__0.mp4 -> 001322
    m = re.search(r"/videos/([^/]+)/", v)
    return m.group(1) if m else None

def main():
    rows = pq.read_table(PARQUET).to_pylist()
    total = matched = missing_scene = ambiguous = parse_fail = 0
    records = []  # (cross_sign, gt) for agreement calc
    for r in rows:
        if r["question_type"] != "obj_rel_direction_easy" or r["fmt"] != "oe":
            continue
        total += 1
        human = next((t["value"] for t in r["conversations"] if t.get("from") == "human"), "")
        gpt = next((t["value"] for t in r["conversations"] if t.get("from") == "gpt"), "").strip().lower()
        if gpt not in ("left", "right"):
            continue
        m = QRE.search(human)
        if not m:
            parse_fail += 1
            continue
        obs, face, tgt = norm(m.group(1)), norm(m.group(2)), norm(m.group(3))
        scene = scene_from_video(r["video"])
        objs = load_scene_objects(scene) if scene else None
        if objs is None:
            missing_scene += 1
            continue
        # require each of the three objects to resolve to exactly one instance
        if any(k not in objs or len(objs[k]) != 1 for k in (obs, face, tgt)):
            ambiguous += 1
            continue
        (ox, oz) = objs[obs][0]
        (fx, fz) = objs[face][0]
        (tx, tz) = objs[tgt][0]
        fdx, fdz = fx - ox, fz - oz          # facing vector
        ddx, ddz = tx - ox, tz - oz          # observer->target
        cross = fdx * ddz - fdz * ddx        # 2D cross product
        records.append((cross, gpt))
        matched += 1

    # Resolve the single global handedness bit: try both mappings, keep the better.
    def agreement(pos_is_right):
        ok = 0
        for cross, gt in records:
            pred = ("right" if cross < 0 else "left") if pos_is_right else ("left" if cross < 0 else "right")
            ok += (pred == gt)
        return ok / len(records) if records else 0.0

    a1 = agreement(True)
    a2 = agreement(False)
    best = max(a1, a2)
    conv = "cross<0 => right" if a1 >= a2 else "cross<0 => left"

    print("=== Branch A Geometric-Oracle Spike (obj_rel_direction_easy, oe) ===")
    print(f"total easy-oe questions:      {total}")
    print(f"parse failures:               {parse_fail}")
    print(f"scene file missing locally:   {missing_scene}")
    print(f"ambiguous (0 or >1 instance): {ambiguous}")
    print(f"evaluated (unambiguous):      {matched}")
    print(f"chosen handedness convention: {conv}")
    print(f"AGREEMENT: {best:.4f}  ({int(best*matched)}/{matched})")
    print(f"  [both conventions: cross<0=>right {a1:.4f} | cross<0=>left {a2:.4f}]")
    print(f"GATE (>=0.95): {'PASS -> Branch A' if best >= 0.95 else 'FAIL'}")

if __name__ == "__main__":
    main()
