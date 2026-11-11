"""Classify every audited DexH2R sequence as GOOD / FIXABLE / BAD with named reasons.

Thresholds live here (not in audit.py) so they can be tuned without recomputing. 15 fps, distances in cm/mm.
  BAD      a failure that refinement cannot or should not fix (tracking lost, broken handover, ...)
  FIXABLE  structurally fine, but penetration / small contact gaps that our optimiser corrects
  GOOD     already clean (no penetration beyond tolerance, contact where expected)
usage: python classify.py <audit_dir> <out_prefix>   ->  <out_prefix>.csv, <out_prefix>_summary.json, printed summary
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

audit_dir, prefix = Path(sys.argv[1]), sys.argv[2]
refine_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None  # post-refinement mode: logs/refine_all (guard flags)
rows = [json.loads(l) for f in sorted(audit_dir.glob("audit_task*.jsonl")) for l in open(f)]
if refine_dir:
    guard = {}
    for f in refine_dir.glob("metrics_*.jsonl"):
        for l in open(f):
            m = json.loads(l); guard[m["seq"]] = m.get("guard", {})
    for r in rows:
        r["guard"] = guard.get(r["seq"], {"flag": True, "missing": True})

# rule name -> (description, predicate). Every BAD rule is a named, checkable reason.
BAD = {
    "load_error":        ("file missing/corrupt, NaN, or streams of different length",
                          lambda r: "error" in r or r.get("nan") or r.get("len_mismatch")),
    "hand_never_touches": ("human hand never comes within 2 cm of the object",
                          lambda r: r["h_never_touch"]),
    "hand_far_while_holding": ("human is the only holder but its hand is >3 cm from the object for >=8 frames in a row or >20% of the giver phase",
                          lambda r: r["h_far_giver_run"] >= 8 or r["h_far_giver_frac"] > 0.20),
    "object_floats":     ("object moves (>5 cm/s) for >=8 frames in a row while neither hand touches it",
                          lambda r: r["float_any_run"] >= 8),
    "hand_frozen":       ("MANO parameters frozen for >=5 frames, or wrist static while the object moves for >=10 frames",
                          lambda r: r["frozen"] >= 5 or r["h_static_moving"] >= 10),
    "robot_never_grasps": ("robot hand never comes within 2 cm of the object after its grasp frame",
                          lambda r: not r["r_touch_after_grasp"]),
    "robot_drops_object": ("after the human lets go, the robot is >3 cm from the object for >=8 frames or >30% of the time",
                          lambda r: r["r_far_recv_run"] >= 8 or r["r_far_recv_frac"] > 0.30),
    "no_handover":       ("human never lets go, or is not touching the object when the robot grasps (>3 cm)",
                          lambda r: r["no_release"] or r["h_far_at_grasp_cm"] > 3),
    "too_short":         ("giver phase < 15 frames (1 s) or < 5 frames after the release",
                          lambda r: r["giver_len"] < 15 or r["post_release"] < 5),
    "tracking_jumps":    ("wrist or object jumps faster than 3 m/s, or object rotation jumps >30 deg in one frame",
                          lambda r: r["wrist_vmax"] > 3.0 or r["obj_vmax"] > 3.0 or r["obj_rot_jumps_30"] > 0),
    "extreme_penetration": ("hand or robot >45 mm inside the object (beyond what refinement can fix plausibly)",
                          lambda r: r["h_pen_p90_mm"] > 45 or r["r_pen_p90_mm"] > 45),
}
if refine_dir:  # rules that only make sense after our optimiser has run
    BAD.update({
        "refine_guard":      ("optimiser had to move the wrist >120 mm or the object >80 mm / 35 deg (p95) from the measurement",
                              lambda r: r["guard"].get("flag", False)),
        "residual_penetration": ("human >5 mm or robot >10 mm still inside the object after refinement (p90)",
                              lambda r: r["h_pen_p90_mm"] > 5 or r["r_pen_p90_mm"] > 10),
        "human_robot_intersect": ("robot surface >10 mm inside the human hand for >=3 frames",
                              lambda r: r.get("hr_pen_frames_10mm", 0) >= 3),
    })
FIX = {
    "human_penetration": ("human hand >5 mm inside the object (p90 of giver phase)", lambda r: r["h_pen_p90_mm"] > 5),
    "robot_penetration": ("robot hand >5 mm inside the object (p90 after handover)", lambda r: r["r_pen_p90_mm"] > 5),
    "small_contact_gaps": ("some frames with the holding hand >3 cm away (below the BAD threshold)",
                           lambda r: r["h_far_giver_run"] > 0 or r["r_far_recv_run"] > 0),
}

out_rows, cls_count, bad_count, fix_count = [], Counter(), Counter(), Counter()
by_subj, by_obj = defaultdict(Counter), defaultdict(Counter)
for r in rows:
    bad = [k for k, (_, f) in BAD.items() if ("error" in r and k == "load_error") or ("error" not in r and f(r))]
    fix = [] if bad else [k for k, (_, f) in FIX.items() if f(r)]
    cls = "BAD" if bad else ("FIXABLE" if fix else "GOOD")
    cls_count[cls] += 1; bad_count.update(bad); fix_count.update(fix)
    by_subj[r["seq"].split("/")[0]][cls] += 1; by_obj[r["seq"].split("/")[1]][cls] += 1
    out_rows.append({"seq": r["seq"], "class": cls, "reasons": ";".join(bad or fix),
                     **{k: r.get(k) for k in ("side", "T", "grasp", "h_on", "release", "giver_len", "h_far_giver_run",
                        "h_far_giver_frac", "float_any_run", "frozen", "h_static_moving", "r_far_recv_run",
                        "h_pen_p90_mm", "r_pen_p90_mm", "wrist_vmax", "obj_vmax", "obj_rot_jumps_30", "hr_pen_max_mm", "hr_pen_frames_10mm")}})

with open(prefix + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
N = len(rows)
summary = {
    "n": N, "classes": dict(cls_count),
    "bad_reasons": {k: {"n": bad_count[k], "desc": BAD[k][0],
                        "examples": [o["seq"] for o in out_rows if k in o["reasons"].split(";")][:6]} for k in BAD},
    "fix_reasons": {k: {"n": fix_count[k], "desc": FIX[k][0]} for k in FIX},
    "by_subject": {k: dict(v) for k, v in sorted(by_subj.items(), key=lambda kv: int(kv[0]))},
    "by_object": {k: dict(v) for k, v in sorted(by_obj.items())},
}
json.dump(summary, open(prefix + "_summary.json", "w"), indent=1)

print(f"{N} sequences:  " + "  ".join(f"{c} {cls_count[c]} ({100 * cls_count[c] / N:.1f}%)" for c in ("GOOD", "FIXABLE", "BAD")))
print("\nBAD reasons (a sequence can have several):")
for k in BAD:
    print(f"  {k:22s} {bad_count[k]:5d}  {BAD[k][0]}")
print("\nFIXABLE reasons:")
for k in FIX:
    print(f"  {k:22s} {fix_count[k]:5d}  {FIX[k][0]}")
worst = sorted(by_subj.items(), key=lambda kv: -kv[1]["BAD"] / sum(kv[1].values()))[:6]
print("\nsubjects with the highest BAD share:", ", ".join(f"{s}: {v['BAD']}/{sum(v.values())}" for s, v in worst))
worst_o = sorted(by_obj.items(), key=lambda kv: -kv[1]["BAD"] / sum(kv[1].values()))[:6]
print("objects with the highest BAD share: ", ", ".join(f"{s}: {v['BAD']}/{sum(v.values())}" for s, v in worst_o))
