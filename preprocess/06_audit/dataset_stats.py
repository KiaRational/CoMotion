"""Dataset statistics for DexH2R (raw vs. refined), split-aware.

Reads the audit jsonl files (raw + refined), the classification CSVs, the official split and the optimiser logs.
Official split (DexH2R DynamicMotion.py): train = train subject AND train object; test = everything else that
involves a val/test subject or object. We also break test down into unseen-subject / unseen-object / both.
usage: python dataset_stats.py <raw_audit_dir> <ref_audit_dir> <raw_quality.csv> <ref_quality.csv>
                               <dataset_split.json> <refine_metrics_dir> <out_prefix>
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

raw_dir, ref_dir, raw_csv, ref_csv, split_f, rmet, prefix = sys.argv[1:8]
FPS = 15
load = lambda d: {(r := json.loads(l))["seq"]: r for f in sorted(Path(d).glob("audit_task*.jsonl")) for l in open(f)}  # noqa: E731
raw, ref = load(raw_dir), load(ref_dir)
qraw = {r["seq"]: r for r in csv.DictReader(open(raw_csv))}
qref = {r["seq"]: r for r in csv.DictReader(open(ref_csv))}
guard = {}
for f in Path(rmet).glob("metrics_*.jsonl"):
    for l in open(f):
        m = json.loads(l); guard[m["seq"]] = m
sp = json.load(open(split_f))
TRs, TRo = set(sp["train_sub_names"]), set(sp["train_obj"])
VAs, VAo = set(sp["val_sub_names"]), set(sp["val_obj"])
TEs, TEo = set(sp["test_sub_names"]), set(sp["test_obj"])


def split_of(seq):
    s, o = int(seq.split("/")[0]), seq.split("/")[1]
    if s in TRs and o in TRo:
        return "train"
    if s not in TEs and o not in TEo:  # involves a val subject/object but no test one
        return "val"
    return "test"


def novelty(seq):
    s, o = int(seq.split("/")[0]), seq.split("/")[1]
    ns, no = s not in TRs, o not in TRo
    return "seen" if not (ns or no) else ("unseen_subject+object" if ns and no else ("unseen_subject" if ns else "unseen_object"))


def desc(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {}
    return {"n": int(len(x)), "min": round(float(x.min()), 2), "p10": round(float(np.percentile(x, 10)), 2),
            "median": round(float(np.median(x)), 2), "mean": round(float(x.mean()), 2),
            "p90": round(float(np.percentile(x, 90)), 2), "max": round(float(x.max()), 2)}


seqs = sorted(raw)
ok = [s for s in seqs if "error" not in raw[s]]
S = {"n_sequences": len(seqs), "n_load_errors": len(seqs) - len(ok),
     "n_subjects": len({s.split("/")[0] for s in seqs}), "n_objects": len({s.split("/")[1] for s in seqs}),
     "missing_subjects_vs_split": sorted(set(sp["all_sub_names"]) - {int(s.split("/")[0]) for s in seqs}),
     "hand_side": dict(Counter(raw[s]["side"] for s in ok))}
T = np.array([raw[s]["T"] for s in ok])
S["length_frames"] = desc(T); S["length_seconds"] = desc(T / FPS)
S["total_hours"] = round(float(T.sum()) / FPS / 3600, 2); S["total_frames"] = int(T.sum())

# phases (raw timing; refined timing is near-identical, reported separately)
def phases(A):
    P = defaultdict(list)
    for s in ok:
        r = A.get(s)
        if not r or "error" in r:
            continue
        P["reach_before_pickup_frames"].append(r["h_on"] if r["h_on"] >= 0 else None)
        P["giver_frames (human holds alone)"].append(r["giver_len"])
        P["cohold_frames (both hold)"].append(r["cohold_len"])
        P["robot_only_frames (after release)"].append(r["post_release"])
        P["grasp_frame_frac_of_T"].append(r["grasp"] / r["T"])
        P["wrist_peak_speed_m_s"].append(r["wrist_vmax"]); P["object_peak_speed_m_s"].append(r["obj_vmax"])
        P["palm_peak_speed_m_s"].append(r["palm_vmax"])
        P["human_pen_p90_mm (giver)"].append(r["h_pen_p90_mm"]); P["robot_pen_p90_mm (robot-only)"].append(r["r_pen_p90_mm"])
        P["human_gap_at_grasp_cm"].append(r["h_far_at_grasp_cm"])
        if "hr_pen_max_mm" in r:
            P["human_robot_intersection_max_mm"].append(r["hr_pen_max_mm"])
    return {k: desc(v) for k, v in P.items()}


S["raw_per_sequence"] = phases(raw)
S["refined_per_sequence"] = phases(ref)
g = [guard[s]["guard"] for s in ok if s in guard]
S["optimiser_change_from_raw"] = {
    "wrist_shift_p95_mm": desc([x["wrist_p95_mm"] for x in g]), "object_shift_p95_mm": desc([x["obj_p95_mm"] for x in g]),
    "object_rot_p95_deg": desc([x["obj_rot_p95_deg"] for x in g]),
    "shared_object_offset_mm": desc([x.get("shared_offset_mm") for x in g]),
    "shared_object_offset_deg": desc([x.get("shared_offset_deg") for x in g]),
    "flagged": int(sum(x["flag"] for x in g)),
    "started_from_raw_fallback": int(sum(bool(guard[s].get("fallback_from_gfm")) for s in ok if s in guard)),
    "runtime_sec": desc([guard[s].get("sec") for s in ok if s in guard])}

# quality classes
def classes(Q, sub=None):
    c = Counter(Q[s]["class"] for s in (sub or seqs) if s in Q)
    return {k: c.get(k, 0) for k in ("GOOD", "FIXABLE", "BAD")}


def reasons(Q):
    c = Counter()
    for s in seqs:
        if s in Q and Q[s]["class"] == "BAD":
            c.update(Q[s]["reasons"].split(";"))
    return dict(c.most_common())


S["quality_raw"] = {"classes": classes(qraw), "bad_reasons": reasons(qraw)}
S["quality_refined"] = {"classes": classes(qref), "bad_reasons": reasons(qref)}
trans = Counter(f"{qraw[s]['class']}->{qref[s]['class']}" for s in seqs if s in qraw and s in qref)
S["quality_transitions_raw_to_refined"] = dict(trans.most_common())
usable = [s for s in seqs if s in qref and qref[s]["class"] != "BAD"]
S["usable_after_refinement"] = {"n": len(usable), "frames": int(sum(ref[s]["T"] for s in usable)),
                                "hours": round(sum(ref[s]["T"] for s in usable) / FPS / 3600, 2)}

# splits
by_split, by_nov = defaultdict(list), defaultdict(list)
for s in seqs:
    by_split[split_of(s)].append(s); by_nov[novelty(s)].append(s)
S["splits"] = {k: {"n": len(v), "subjects": len({x.split('/')[0] for x in v}), "objects": len({x.split('/')[1] for x in v}),
                   "refined_classes": classes(qref, v), "usable": sum(1 for x in v if x in usable)}
               for k, v in sorted(by_split.items())}
S["test_novelty"] = {k: {"n": len(v), "refined_classes": classes(qref, v)} for k, v in sorted(by_nov.items())}

# per object / per subject
po, ps = defaultdict(list), defaultdict(list)
for s in seqs:
    po[s.split("/")[1]].append(s); ps[s.split("/")[0]].append(s)
obj_split = {o: ("train" if o in TRo else "val" if o in VAo else "test") for o in po}
S["per_object"] = {o: {"split": obj_split[o], "n": len(v), **classes(qref, v)} for o, v in sorted(po.items())}
S["per_subject"] = {k: {"split": "train" if int(k) in TRs else "val" if int(k) in VAs else "test", "n": len(v), **classes(qref, v)}
                    for k, v in sorted(ps.items(), key=lambda kv: int(kv[0]))}
json.dump(S, open(prefix + ".json", "w"), indent=1)

# ---------------- markdown
L = [f"# DexH2R dataset statistics\n",
     f"{S['n_sequences']} sequences | {S['n_subjects']} subjects | {S['n_objects']} objects | "
     f"{S['total_frames']} frames = {S['total_hours']} h at {FPS} fps | hands {S['hand_side']} | "
     f"subjects missing vs. official split: {S['missing_subjects_vs_split']}\n",
     "## Quality (GOOD / FIXABLE / BAD)\n", "| | GOOD | FIXABLE | BAD |", "|---|---|---|---|"]
for k in ("quality_raw", "quality_refined"):
    c = S[k]["classes"]; L.append(f"| {k.split('_')[1]} | {c['GOOD']} | {c['FIXABLE']} | {c['BAD']} |")
L.append(f"\nUsable after refinement (not BAD): **{S['usable_after_refinement']['n']}** sequences, "
         f"{S['usable_after_refinement']['hours']} h\n")
L.append("Transitions raw -> refined: " + ", ".join(f"{k} {v}" for k, v in S["quality_transitions_raw_to_refined"].items()) + "\n")
L.append("BAD reasons, refined (a sequence can have several): " + ", ".join(f"{k} {v}" for k, v in S["quality_refined"]["bad_reasons"].items()) + "\n")
L.append("## Splits (official DexH2R rule)\n\n| split | seqs | subjects | objects | GOOD | FIXABLE | BAD | usable |\n|---|---|---|---|---|---|---|---|")
for k, v in S["splits"].items():
    c = v["refined_classes"]; L.append(f"| {k} | {v['n']} | {v['subjects']} | {v['objects']} | {c['GOOD']} | {c['FIXABLE']} | {c['BAD']} | {v['usable']} |")
L.append("\n| novelty | seqs | GOOD | FIXABLE | BAD |\n|---|---|---|---|---|")
for k, v in S["test_novelty"].items():
    c = v["refined_classes"]; L.append(f"| {k} | {v['n']} | {c['GOOD']} | {c['FIXABLE']} | {c['BAD']} |")
L.append("\n## Per-sequence distributions\n\n| quantity | data | p10 | median | mean | p90 | max |\n|---|---|---|---|---|---|---|")
for tag, key in (("raw", "raw_per_sequence"), ("refined", "refined_per_sequence")):
    for q, d in S[key].items():
        if d and (tag == "raw" or "pen" in q or "gap" in q or "intersection" in q):
            L.append(f"| {q} | {tag} | {d['p10']} | {d['median']} | {d['mean']} | {d['p90']} | {d['max']} |")
L.append(f"| length (frames) | raw | {S['length_frames']['p10']} | {S['length_frames']['median']} | {S['length_frames']['mean']} | "
         f"{S['length_frames']['p90']} | {S['length_frames']['max']} |")
L.append("\n## Optimiser change from the measurement\n\n| quantity | p10 | median | p90 | max |\n|---|---|---|---|---|")
for q, d in S["optimiser_change_from_raw"].items():
    if isinstance(d, dict) and d:
        L.append(f"| {q} | {d['p10']} | {d['median']} | {d['p90']} | {d['max']} |")
L.append(f"\nflagged: {S['optimiser_change_from_raw']['flagged']}, re-run from raw: {S['optimiser_change_from_raw']['started_from_raw_fallback']}\n")
L.append("## Per object (refined classes)\n\n| object | split | n | GOOD | FIXABLE | BAD |\n|---|---|---|---|---|---|")
for o, v in S["per_object"].items():
    L.append(f"| {o} | {v['split']} | {v['n']} | {v['GOOD']} | {v['FIXABLE']} | {v['BAD']} |")
L.append("\n## Per subject (refined classes)\n\n| subject | split | n | GOOD | FIXABLE | BAD |\n|---|---|---|---|---|---|")
for k, v in S["per_subject"].items():
    L.append(f"| {k} | {v['split']} | {v['n']} | {v['GOOD']} | {v['FIXABLE']} | {v['BAD']} |")
Path(prefix + ".md").write_text("\n".join(L) + "\n")
print("\n".join(L[:40]))
