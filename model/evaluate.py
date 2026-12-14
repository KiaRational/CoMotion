"""Per-sequence physics / handover metrics of sampled (or recorded) windows written by sample.py.

All distances are exact signed distances to the object mesh (Open3D, negative = inside) for every MANO vertex and a dense
Shadow-hand surface sample, every frame (same geometry as preprocess/06_audit/audit.py). Windows are in forward time; the giver is the human for H->R and the robot for R->H (role-swap dataset, v3).
Mirrored (left-hand) role-swap clips use the "<obj>_mirror" meshes: pass the role-swap object_model dir.
Per sequence (one json line):
  h_pen_p90 / r_pen_p90     90th percentile over frames of the deepest penetration of that hand (mm)
  h_cratio / r_cratio       fraction of the hand's vertices within 5 mm of the surface, over frames the hand touches
  h_ciou / r_ciou           IoU of the hand contact map (vertices touching in >= 20 % of its contact frames) vs the
                            recorded window (needs --gt)
  h_drift / r_drift         largest object displacement in the holding hand's (wrist / palm) frame over the frames it carries
                            the object (touches it while it moves and the other hand does not), from the first one (cm); h_spin the same rotation (deg),
                            h_spin_rate the mean rotation in the hand per frame (deg)
  ho_dist / ho_dist_err     human-wrist to robot-palm distance at the hand-over event (first frame both touch) and its
                            absolute difference to the recorded window's (cm)
  t_both                    hand-over event frame (diversity of timing)
  float_pct                 % of frames of the holding phase (first .. last touch by any hand) nobody touches the object
  rest_v                    mean object speed while nobody touches it (mm/frame) -- objects moving on their own
  clear_frames              frames where the robot surface is more than CLEAR_MM inside the closed MANO mesh
  order_ok                  giver grasps -> both hold -> giver releases (receiver holds at the end), receiver not first
  success                   order_ok and both pen_p90 <= PEN_OK and float_pct <= FLOAT_OK and clear_frames == 0
Run from DexH2R/GraspAndMotionet.
usage: python evaluate.py <mode_dir> <obj_dir> <mano_np_dir> <out.jsonl> [--gt <recorded gt dir>]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, open3d as o3d, torch, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("obj_dir"); ap.add_argument("mano_dir"); ap.add_argument("out")
ap.add_argument("--gt", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--contact_mm", type=float, default=10.0, help="hand touches the object")
ap.add_argument("--cmap_mm", type=float, default=5.0); ap.add_argument("--clear_mm", type=float, default=5.0)
ap.add_argument("--move_mm", type=float, default=1.0, help="object counts as carried above this speed (mm/frame)")
ap.add_argument("--pen_ok", type=float, default=5.0); ap.add_argument("--float_ok", type=float, default=10.0)
a = ap.parse_args()
root, obj_dir, mano_dir = Path(a.root), Path(a.obj_dir), Path(a.mano_dir)
torch.set_num_threads(4)
hand = get_e3m5_handmodel("cpu")
models = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                       flat_hand_mean=True) for s in ("left", "right")}


def capped(faces):  # close MANO at the wrist (fan to the boundary centroid, vertex 778), as in audit.py
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    bnd = set(map(tuple, u[c == 1]))
    cap = [[b, a_, 778] for f in faces for a_, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])) if tuple(sorted((a_, b))) in bnd]
    return np.concatenate([faces.astype(np.uint32), np.array(cap, np.uint32)]), np.unique(np.array(list(bnd)))


FACES = {s: capped(np.asarray(m.faces)) for s, m in models.items()}
scenes = {}


def scene(obj):
    if obj not in scenes:
        m = trimesh.load(obj_dir / f"{obj}.obj", force="mesh")
        rc = o3d.t.geometry.RaycastingScene()
        rc.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
        scenes[obj] = rc
    return scenes[obj]


def signed(rc, pts, pose):
    inv = np.linalg.inv(pose)
    loc = np.einsum("tij,tnj->tni", inv[:, :3, :3], pts) + inv[:, None, :3, 3]
    T, N = loc.shape[:2]
    return rc.compute_signed_distance(o3d.core.Tensor(loc.reshape(-1, 3).astype(np.float32)), nsamples=3).numpy().reshape(T, N)


def hr_pen(hv, rv, side):
    """robot points inside the closed MANO mesh, deepest per frame (mm); only frames with the hands within 2 cm"""
    faces, ring = FACES[side]; T = len(hv); pen = np.zeros(T)
    for i in range(T):
        d, _ = cKDTree(hv[i]).query(rv[i], distance_upper_bound=0.02)
        if not np.isfinite(d).any():
            continue
        sc = o3d.t.geometry.RaycastingScene()
        v = np.vstack([hv[i], hv[i][ring].mean(0, keepdims=True)]).astype(np.float32)
        sc.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(faces))
        sd = sc.compute_signed_distance(o3d.core.Tensor(rv[i][np.isfinite(d)].astype(np.float32)), nsamples=3).numpy()
        pen[i] = max(0.0, -float(sd.min())) * 1000
    return pen


def runs_of(m):
    idx = np.where(m)[0]
    return np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else []


def clean(m, k=3):
    """drop contact / no-contact flickers shorter than k frames"""
    m = m.copy()
    for val in (True, False):
        for r in runs_of(m == val):
            if len(r) < k and r[0] > 0 and r[-1] < len(m) - 1:
                m[r] = not val
    return m


def load(seq):
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    q = torch.load(seq / "qpos.pt", weights_only=False).float()
    op = torch.load(seq / "obj_pose.pt", weights_only=False).float().numpy().astype(np.float64)
    mp = torch.load(seq / f"{side}_mano.pt", weights_only=False).float()
    with torch.no_grad():
        o = models[side](betas=mp[:, 51:], global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
        lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
    hv = o.vertices.numpy().astype(np.float64)
    rv = np.concatenate([v.cpu().numpy()[:, ::3] for v in lv], axis=1).astype(np.float64)
    frames = {"h": (o.joints[:, 0].numpy().astype(np.float64), Rot.from_rotvec(mp[:, 3:6].numpy()).as_matrix()),
              "r": (q[:, :3].numpy().astype(np.float64), Rot.from_rotvec(q[:, 3:6].numpy()).as_matrix())}
    rc = scene(seq.parts[-2])
    return dict(side=side, op=op, hv=hv, rv=rv, frames=frames, dH=signed(rc, hv, op) * 1000, dR=signed(rc, rv, op) * 1000)


def cmap(d, touch):
    """binary hand contact map: vertices within cmap_mm in >= 20 % of the frames the hand touches"""
    if not touch.any():
        return None
    return (d[touch] < a.cmap_mm).mean(0) >= 0.2


def iou(m1, m2):
    if m1 is None or m2 is None:
        return np.nan
    u = (m1 | m2).sum()
    return float((m1 & m2).sum() / u) if u else np.nan


def metrics(s, giver="h"):
    op, T = s["op"], len(s["op"])
    v = np.r_[0, np.linalg.norm(np.diff(op[:, :3, 3], axis=0), axis=1)] * 1000          # object speed (mm / frame)
    w = np.r_[0, np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", op[1:, :3, :3], op[:-1, :3, :3]) - 1) / 2, -1, 1)))]
    carried = (v > a.move_mm) | (w > 1.0)                                                # the object is being moved
    hmin, rmin = s["dH"].min(1), s["dR"].min(1)
    hc, rc = clean(hmin < a.contact_mm), clean(rmin < a.contact_mm)
    r = {"T": T}
    for k, d, c, dmin in (("h", s["dH"], hc, hmin), ("r", s["dR"], rc, rmin)):
        r[f"{k}_pen_p90"] = float(np.percentile(np.maximum(-dmin, 0), 90))
        r[f"{k}_cratio"] = float((d[c] < a.cmap_mm).mean()) if c.any() else np.nan
        # drift / spin in the holding hand's frame while it CARRIES the object (touches it and the object moves),
        # relative to the first carried frame (= grasp established); spin_rate = mean rotation per consecutive carried frame
        rr = np.where(c & ~(rc if k == "h" else hc) & carried)[0]              # sole holder only
        if len(rr) > 5:
            p, R = s["frames"][k]
            rel = np.einsum("tji,tj->ti", R[rr], op[rr, :3, 3] - p[rr])
            Rr = np.einsum("tji,tjk->tik", R[rr], op[rr, :3, :3])
            r[f"{k}_drift"] = float(np.linalg.norm(rel - rel[0], axis=1).max() * 100)
            cs = (np.einsum("tij,ij->t", Rr, Rr[0]) - 1) / 2
            r[f"{k}_spin"] = float(np.degrees(np.arccos(np.clip(cs, -1, 1))).max())
            cons = np.diff(rr) == 1
            st = (np.einsum("tij,tij->t", Rr[1:], Rr[:-1]) - 1) / 2
            r[f"{k}_spin_rate"] = float(np.degrees(np.arccos(np.clip(st[cons], -1, 1))).mean()) if cons.any() else np.nan
        else:
            r[f"{k}_drift"] = r[f"{k}_spin"] = r[f"{k}_spin_rate"] = np.nan
    both = hc & rc
    t_both = int(np.argmax(both)) if both.any() else -1
    r["t_both"] = t_both
    ph, pr = s["frames"]["h"][0], s["frames"]["r"][0]
    r["ho_dist"] = float(np.linalg.norm(ph[t_both] - pr[t_both]) * 100) if t_both >= 0 else np.nan
    anyc = hc | rc
    if anyc.any():
        lo, hi = np.argmax(anyc), T - np.argmax(anyc[::-1])
        r["float_pct"] = float((~anyc[lo:hi]).mean() * 100)
    else:
        r["float_pct"] = 100.0
    r["rest_v"] = float(v[~anyc].mean()) if (~anyc).any() else 0.0
    r["clear_frames"] = int((hr_pen(s["hv"], s["rv"], s["side"]) > a.clear_mm).sum())
    # hand-over order: the giver touches first (or at frame 0), both hold, then the giver lets go while the receiver
    # keeps holding; at the last frame the receiver holds and the giver does not
    gc, rcv = (hc, rc) if giver == "h" else (rc, hc)
    t_g = int(np.argmax(gc)) if gc.any() else -1
    t_r = int(np.argmax(rcv)) if rcv.any() else -1
    rel_ok = False
    if t_both >= 0:
        rel_ok = bool((~gc[t_both:] & rcv[t_both:]).any()) and bool(rcv[-1]) and not gc[-1]
    r.update(o_first=int(t_g >= 0 and t_r >= t_g), o_both=int(t_both >= 0), o_rel=int(rel_ok))
    r["order_ok"] = int(t_g >= 0 and t_r >= t_g and t_both >= 0 and rel_ok)
    # pre-grasp "magnet" check: before the giver first touches the object (geometric contact), does the object move
    # while the giver hand is close (5-50 mm) but not touching? and how far does it move in the 5 frames before contact?
    gd = hmin if giver == "h" else rmin
    pre = (np.arange(T) < t_g) & (np.arange(T) > 0)
    near = pre & (gd >= a.contact_mm) & (gd < 50.0)
    r["approach_v"] = float(v[near].mean()) if near.any() else np.nan
    r["premove_mm"] = float(np.linalg.norm(op[t_g, :3, 3] - op[t_g - 5, :3, 3]) * 1000) if t_g >= 5 else np.nan
    r["success"] = int(r["order_ok"] and r["h_pen_p90"] <= a.pen_ok and r["r_pen_p90"] <= a.pen_ok
                       and r["float_pct"] <= a.float_ok and r["clear_frames"] == 0)
    return r, {"h": cmap(s["dH"], hc), "r": cmap(s["dR"], rc)}, r["ho_dist"]


gt_cache = {}


def gt_of(seq):
    """recorded window of a sample: <gt>/<subj>/<obj>/<idx>_<dir>_0"""
    subj, obj, name = seq.parts[-3:]
    g = Path(a.gt) / subj / obj / ("_".join(name.split("_")[:2]) + "_0")
    if str(g) not in gt_cache:
        gi = json.load(open(g / "sample_info.json"))["direction"] if g.exists() else ""
        gt_cache[str(g)] = metrics(load(g), giver="r" if gi == "R->H" else "h")[1:] if g.exists() else None
    return gt_cache[str(g)]


fo = open(a.out, "w")
for seq in sorted(p.parent for p in root.glob("*/*/*/qpos.pt"))[:a.limit or None]:
    t0 = time.time()
    info = json.load(open(seq / "sample_info.json"))
    r = {"seq": "/".join(seq.parts[-3:]), "dir": info["direction"], "mode": info["mode"]}
    try:
        m, cm, hd = metrics(load(seq), giver="r" if info["direction"] == "R->H" else "h")
        r.update(m)
        if a.gt:
            g = gt_of(seq)
            if g is not None:
                gcm, ghd = g
                r["h_ciou"], r["r_ciou"] = iou(cm["h"], gcm["h"]), iou(cm["r"], gcm["r"])
                r["ho_dist_err"] = float(abs(hd - ghd)) if np.isfinite(hd) and np.isfinite(ghd) else np.nan
    except Exception as e:  # keep evaluating
        r["error"] = repr(e)
    r["sec"] = round(time.time() - t0, 2)
    fo.write(json.dumps(r) + "\n"); fo.flush()
print("done", a.out, flush=True)
