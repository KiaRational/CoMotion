"""
For every sample folder (<root>/<subj>/<obj>/<idx>_<dir>_<k>/) it reads qpos.pt, <side>_mano.pt, obj_pose.pt and the
grasp frame g from motion_info.yaml, and measures, in the world frame:
  palm_obj_g_cm     robot palm -> object distance at the grasp frame g      (does the robot reach the object?)
  hand_obj_g_cm     human MANO translation -> object distance at g          (is the giver still at the object?)
  hand_palm_g_cm    human MANO translation -> robot palm at g               (do the two hands meet?)
  obj_in_palm_cm    after g: std of the object position in the palm frame   (does the object stay in the robot hand?)
  jerk_*            mean |third difference| x fps^3 of wrist / palm / object (smoothness, m/s^3)
and, when sample.py ran with --k > 1, the diversity across the k samples of one window:
  div_*_cm          mean pairwise distance between the k trajectories (wrist / palm / object), averaged over frames
The MANO translation is the wrist position up to a constant per-subject offset, so compare each number to the `gt` row
(same windows), not to zero. Use the audit (preprocess/06_audit) for penetration and contact.
usage: python quick_metrics.py gt=<run>/samples/gt joint=<run>/samples/joint indep=<run2>/samples/joint [--json out.json]
"""

import json, sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

FPS = 15


def rotvec_to_matrix(r):
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    k = r / np.maximum(th, 1e-12)
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def jerk(p):
    return float(np.linalg.norm(np.diff(p, 3, axis=0), axis=-1).mean() * FPS ** 3) if len(p) > 3 else np.nan


def per_sample(q, mano, op, g):
    """q [T,30] qpos, mano [T,61], op [T,4,4], g grasp frame -> dict of scalar metrics (numpy only)."""
    T = len(op); g = int(np.clip(g, 0, T - 1))
    palm, wrist, obj = q[:, :3], mano[:, :3], op[:, :3, 3]
    R = rotvec_to_matrix(q[:, 3:6])                                   # palm orientation, world
    rel = np.einsum("tji,tj->ti", R, obj - palm)                      # object in the palm frame
    after = rel[g:] if T - g >= 2 else rel[-2:]
    return {"palm_obj_g_cm": 100 * float(np.linalg.norm(palm[g] - obj[g])),
            "hand_obj_g_cm": 100 * float(np.linalg.norm(wrist[g] - obj[g])),
            "hand_palm_g_cm": 100 * float(np.linalg.norm(wrist[g] - palm[g])),
            "obj_in_palm_cm": 100 * float(np.linalg.norm(after - after.mean(0), axis=-1).mean()),
            "jerk_wrist": jerk(wrist), "jerk_palm": jerk(palm), "jerk_obj": jerk(obj)}, (wrist, palm, obj)


def diversity(trajs):
    """trajs: list over k samples of (wrist, palm, obj) [T,3] -> mean pairwise distance (cm) per stream."""
    out = {}
    for j, name in enumerate(("wrist", "palm", "obj")):
        d = [np.linalg.norm(a[j] - b[j], axis=-1).mean() for a, b in combinations(trajs, 2)]
        out[f"div_{name}_cm"] = 100 * float(np.mean(d))
    return out


def load_root(root):
    import torch
    ld = lambda f: torch.load(f, weights_only=False, map_location="cpu").double().numpy()  # noqa: E731
    rows, groups = [], defaultdict(list)
    for qp in sorted(Path(root).glob("*/*/*/qpos.pt")):
        d = qp.parent
        side = "left" if (d / "left_mano.pt").exists() else "right"
        g = int((d / "motion_info.yaml").read_text().split(":")[1])
        m, tr = per_sample(ld(qp), ld(d / f"{side}_mano.pt"), ld(d / "obj_pose.pt"), g)
        direction = d.name.split("_")[-2]
        rows.append({**m, "dir": direction})
        groups[(d.parent, d.name.rsplit("_", 1)[0])].append(tr)
    div = [diversity(v) for v in groups.values() if len(v) > 1]
    return rows, div


def summarise(rows, div):
    out = {"n": len(rows)}
    for k in rows[0]:
        if k != "dir":
            out[k] = float(np.nanmedian([r[k] for r in rows]))
    for k in (div[0] if div else {}):
        out[k] = float(np.mean([d[k] for d in div]))
    return out


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if "=" in x]
    jout = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    res = {}
    for spec in args:
        name, root = spec.split("=", 1)
        rows, div = load_root(root)
        res[name] = {"all": summarise(rows, div)}
        for d in ("h2r", "r2h"):
            sub = [r for r in rows if r["dir"] == d]
            if sub:
                res[name][d] = summarise(sub, [])
    keys = [k for k in next(iter(res.values()))["all"] if k != "n"]
    print("median over samples (diversity: mean over windows)")
    print(f"{'metric':16s}" + "".join(f"{n:>12s}" for n in res))
    print(f"{'n samples':16s}" + "".join(f"{res[n]['all']['n']:>12d}" for n in res))
    for k in keys:
        print(f"{k:16s}" + "".join(f"{res[n]['all'].get(k, float('nan')):>12.2f}" for n in res))
    if jout:
        json.dump(res, open(jout, "w"), indent=1)
