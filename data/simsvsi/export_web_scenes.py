"""
Export a compact JSON for the web visualizer: a handful of SIMS-VSI scenes with
room outlines + object positions, plus unambiguous obj_rel_direction_easy
questions annotated with the geometric-oracle answer and the ground truth.
"""
import json, re, os
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.abspath(__file__))
ANNOS = os.path.join(ROOT, "annos", "data", "annos")
PARQUET = os.path.join(ROOT, "sims_vsi_200k.parquet")
OUT = os.path.join(os.path.dirname(ROOT), "..", "web", "scenes.json")

QRE = re.compile(
    r"standing by the (.+?) and facing the (.+?), is the (.+?) to the left or the right",
    re.IGNORECASE,
)
N_SCENES = 8
Q_PER_SCENE = 4

def norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())

def scene_from_video(v):
    m = re.search(r"/videos/([^/]+)/", v); return m.group(1) if m else None

def load_scene(scene_id):
    p = os.path.join(ANNOS, scene_id, "house_spec.json")
    if not os.path.exists(p): return None
    return json.load(open(p))

def scene_objects(spec):
    by_type = {}
    def walk(objs):
        for o in objs:
            if "objectType" in o and isinstance(o.get("position"), dict):
                pos = o["position"]
                by_type.setdefault(norm(o["objectType"]), []).append(
                    {"type": o["objectType"], "x": pos["x"], "z": pos["z"]})
            for c in (o.get("children") or []): walk([c])
    walk(spec.get("objects", []))
    return by_type

def oracle(obs, face, tgt):
    fdx, fdz = face["x"] - obs["x"], face["z"] - obs["z"]
    ddx, ddz = tgt["x"] - obs["x"], tgt["z"] - obs["z"]
    cross = fdx * ddz - fdz * ddx
    return "right" if cross < 0 else "left"  # convention from the spike (97.9%)

def parse_wall(wall_id):
    """'wall|6|5.54|3.69|5.54|7.39' -> ((x0,z0),(x1,z1)) or None."""
    try:
        parts = wall_id.split("|")
        nums = [float(p) for p in parts[2:6]]
        if len(nums) == 4:
            return (nums[0], nums[1]), (nums[2], nums[3])
    except (ValueError, IndexError):
        pass
    return None

def door_world_pos(door):
    """World (x,z) of a door: along-wall distance (assetPosition.x) on wall0."""
    seg = parse_wall(door.get("wall0", ""))
    ap = door.get("assetPosition") or {}
    if seg and "x" in ap:
        (x0, z0), (x1, z1) = seg
        L = ((x1 - x0) ** 2 + (z1 - z0) ** 2) ** 0.5
        if L > 1e-6:
            t = max(0.0, min(1.0, ap["x"] / L))
            return {"x": x0 + t * (x1 - x0), "z": z0 + t * (z1 - z0)}
    if seg:  # fall back to wall midpoint
        (x0, z0), (x1, z1) = seg
        return {"x": (x0 + x1) / 2, "z": (z0 + z1) / 2}
    return None

def point_in_poly(x, z, poly):
    """Ray-casting point-in-polygon on x-z vertices."""
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a["z"] > z) != (b["z"] > z):
            xint = (b["x"] - a["x"]) * (z - a["z"]) / (b["z"] - a["z"] + 1e-12) + a["x"]
            if x < xint:
                inside = not inside
    return inside

def load_trajectory(scene_id, traj=0, max_pts=90):
    """Recorded agent path (x,z,heading) from offline_annos, subsampled."""
    p = os.path.join(ANNOS, scene_id, "offline_annos__%d.jsonl" % traj)
    if not os.path.exists(p):
        return []
    pts = []
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                a = d["agent"]["position"]; r = d["agent"].get("rotation", {})
                pts.append({"x": a["x"], "z": a["z"], "h": r.get("y", 0)})
            except (KeyError, ValueError):
                continue
    if len(pts) > max_pts:
        step = len(pts) / max_pts
        pts = [pts[int(i * step)] for i in range(max_pts)]
    return pts

def room_of(pt, rooms):
    """Index of the room whose floor polygon contains pt, else nearest by centroid."""
    for i, r in enumerate(rooms):
        if r["poly"] and point_in_poly(pt["x"], pt["z"], r["poly"]):
            return i
    best, bd = 0, 1e18
    for i, r in enumerate(rooms):
        if not r["poly"]:
            continue
        cx = sum(p["x"] for p in r["poly"]) / len(r["poly"])
        cz = sum(p["z"] for p in r["poly"]) / len(r["poly"])
        d = (cx - pt["x"]) ** 2 + (cz - pt["z"]) ** 2
        if d < bd:
            bd, best = d, i
    return best

def main():
    rows = pq.read_table(PARQUET).to_pylist()
    # group easy-oe questions by scene
    scene_qs = {}
    for r in rows:
        if r["question_type"] != "obj_rel_direction_easy" or r["fmt"] != "oe":
            continue
        s = scene_from_video(r["video"])
        scene_qs.setdefault(s, []).append(r)

    out_scenes = []
    for scene_id, qrows in scene_qs.items():
        if len(out_scenes) >= N_SCENES:
            break
        spec = load_scene(scene_id)
        if not spec:
            continue
        by_type = scene_objects(spec)
        # build clean questions
        qs = []
        for r in qrows:
            human = next((t["value"] for t in r["conversations"] if t.get("from") == "human"), "")
            gt = next((t["value"] for t in r["conversations"] if t.get("from") == "gpt"), "").strip().lower()
            m = QRE.search(human)
            if not m or gt not in ("left", "right"):
                continue
            obs, face, tgt = norm(m.group(1)), norm(m.group(2)), norm(m.group(3))
            if any(k not in by_type or len(by_type[k]) != 1 for k in (obs, face, tgt)):
                continue
            o, f, t = by_type[obs][0], by_type[face][0], by_type[tgt][0]
            qs.append({
                "observer": o, "facing": f, "target": t,
                "observer_name": m.group(1), "facing_name": m.group(2), "target_name": m.group(3),
                "oracle": oracle(o, f, t), "truth": gt,
            })
            if len(qs) >= Q_PER_SCENE:
                break
        if len(qs) < 2:
            continue
        # rooms (floor polygons in x-z) + all objects for context
        rooms = [{"id": rm.get("id", "room|%d" % i), "type": rm.get("roomType", "Room"),
                  "poly": [{"x": v["x"], "z": v["z"]} for v in rm.get("floorPolygon", [])]}
                 for i, rm in enumerate(spec.get("rooms", []))]
        room_index = {r["id"]: i for i, r in enumerate(rooms)}
        objs = [{"type": o["type"], "x": o["x"], "z": o["z"]}
                for lst in by_type.values() for o in lst]
        # doors -> world waypoints + connected room indices (for navigation graph)
        doors = []
        for d in spec.get("doors", []):
            pos = door_world_pos(d)
            r0, r1 = room_index.get(d.get("room0")), room_index.get(d.get("room1"))
            if pos and r0 is not None and r1 is not None:
                doors.append({"x": pos["x"], "z": pos["z"], "r0": r0, "r1": r1})
        # tag each question with observer/target room indices
        for q in qs:
            q["observer_room"] = room_of(q["observer"], rooms)
            q["target_room"] = room_of(q["target"], rooms)
        traj = load_trajectory(scene_id, 0)
        out_scenes.append({"id": scene_id, "rooms": rooms, "objects": objs,
                           "doors": doors, "questions": qs, "trajectory": traj})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"scenes": out_scenes}, open(OUT, "w"))
    print(f"exported {len(out_scenes)} scenes -> {os.path.normpath(OUT)}")
    for s in out_scenes:
        print(f"  scene {s['id']}: {len(s['rooms'])} rooms, {len(s['doors'])} doors, "
              f"{len(s['objects'])} objects, {len(s['questions'])} questions, "
              f"{len(s['trajectory'])} trajectory pts")

if __name__ == "__main__":
    main()
