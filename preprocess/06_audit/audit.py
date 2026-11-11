"""Data-quality audit of DexH2R: per-sequence failure measurements for every sequence (raw data, no refinement).

Distances are exact signed distances to the object mesh (Open3D; negative = inside / penetration) for every
human MANO vertex and a dense robot-surface sample, every frame. Phases come from the data itself:
  h_on    first frame the human touches the object (<2 cm)
  g       annotated robot grasp-begin frame (motion_info.yaml)
  rel     first frame after g where the human is no longer in contact (human lets go)
  giver   [h_on, g)   only the human should be holding the object
  cohold  [g, rel)    both
  recv    [rel+3, T)  only the robot should be holding it
All raw measurements are saved; classification thresholds are applied separately (classify.py) so they can be
tuned without recomputing.
Run from DexH2R/GraspAndMotionet (repo hand model). usage: python audit.py <motion_root> <obj_dir> <mano_np_dir> <out.jsonl> subj ...
"""
import json, sys, time
from pathlib import Path
import numpy as np, open3d as o3d, torch, trimesh
from scipy.spatial import cKDTree

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

root, obj_dir, mano_dir, out = map(Path, sys.argv[1:5])
subjects = sys.argv[5:]
torch.set_num_threads(4)
FPS, CONTACT, FAR = 15, 0.02, 0.03
hand = get_e3m5_handmodel("cpu")
models = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                       flat_hand_mean=True) for s in ("left", "right")}
scenes = {}


def capped(faces):
    """MANO is open at the wrist: close it with a fan to an extra vertex (index 778 = boundary centroid)."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    bnd = u[c == 1]  # boundary edges (unordered); orient each using the face it came from
    oriented = [(a, b) for f in faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])) if tuple(sorted((a, b))) in set(map(tuple, bnd))]
    cap = np.array([[b, a, 778] for a, b in oriented], np.uint32)
    return np.concatenate([faces.astype(np.uint32), cap]), np.unique(bnd)


FACES, RING = {}, {}
for _s in models:
    FACES[_s], RING[_s] = capped(np.asarray(models[_s].faces))


def scene(obj):
    if obj not in scenes:
        m = trimesh.load(obj_dir / f"{obj}.obj", force="mesh")
        rc = o3d.t.geometry.RaycastingScene()
        rc.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
        scenes[obj] = rc
    return scenes[obj]


def signed(rc, pts, pose):
    """[T,N,3] world points -> [T,N] signed distance to the posed object (m, negative inside)."""
    inv = np.linalg.inv(pose)
    loc = np.einsum("tij,tnj->tni", inv[:, :3, :3], pts) + inv[:, None, :3, 3]
    T, N = loc.shape[:2]
    d = rc.compute_signed_distance(o3d.core.Tensor(loc.reshape(-1, 3).astype(np.float32)), nsamples=3).numpy()
    return d.reshape(T, N)


def runs(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def hr_intersection(hv, rv, faces, ring):
    """Human-robot interpenetration: per frame, robot surface points inside the closed MANO mesh (mm, 0 if none).
    Only frames where the hands are within 2 cm are tested."""
    T = len(hv); pen = np.zeros(T); close = np.zeros(T, bool)
    for i in range(T):
        d, _ = cKDTree(hv[i]).query(rv[i], distance_upper_bound=0.02)
        if not np.isfinite(d).any():
            continue
        close[i] = True
        sc = o3d.t.geometry.RaycastingScene()
        v = np.vstack([hv[i], hv[i][ring].mean(0, keepdims=True)]).astype(np.float32)
        sc.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(faces))
        p = rv[i][np.isfinite(d)].astype(np.float32)
        sd = sc.compute_signed_distance(o3d.core.Tensor(p), nsamples=3).numpy()
        pen[i] = max(0.0, -float(sd.min())) * 1000
    return pen, close


def rot_step_deg(R):
    rel = np.einsum("tji,tjk->tik", R[:-1], R[1:])
    c = np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.r_[0, np.degrees(np.arccos(c))]


def frac(x, m):
    return float(x[m].mean()) if m.any() else 0.0


fo = open(out, "a")
for subj in subjects:
    for seq in sorted(p.parent for p in (root / subj).glob("*/*/qpos.pt")):
        t0 = time.time()
        s = "/".join(seq.parts[-3:]); obj = seq.parts[-2]
        r = {"seq": s, "subject": int(seq.parts[-3]), "object": obj}
        try:
            side = "left" if (seq / "left_mano.pt").exists() else "right"
            q = torch.load(seq / "qpos.pt", weights_only=False).float()
            op = torch.load(seq / "obj_pose.pt", weights_only=False).float().numpy().astype(np.float64)
            mp = torch.load(seq / f"{side}_mano.pt", weights_only=False).float()
            g = int((seq / "motion_info.yaml").read_text().split(":")[1]); T = len(op)
            r.update(side=side, T=T, grasp=g, len_mismatch=int(len(q) != T or len(mp) != T),
                     nan=int(bool(torch.isnan(q).any() or torch.isnan(mp).any() or np.isnan(op).any())))
            with torch.no_grad():
                o = models[side](betas=mp[:, 51:], global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
                lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
            hv = o.vertices.numpy().astype(np.float64); wr = o.joints[:, 0].numpy()
            rv = np.concatenate([v.cpu().numpy()[:, ::3] for v in lv], axis=1).astype(np.float64)
            rc = scene(obj)
            dH = signed(rc, hv, op); dR = signed(rc, rv, op)
            hmin, rmin = dH.min(1), dR.min(1)                       # signed: <0 = penetrating
            hgap, rgap = np.maximum(hmin, 0), np.maximum(rmin, 0)    # distance when not touching
            hpen, rpen = np.maximum(-hmin, 0), np.maximum(-rmin, 0)  # penetration depth
            hc = hmin < CONTACT; rcn = rmin < CONTACT
            h_on = int(np.argmax(hc)) if hc.any() else -1
            after = np.where(~hc[g:])[0] if g < T else np.array([])
            rel = int(g + after[0]) if len(after) else -1
            idx = np.arange(T)
            giver = (idx >= max(h_on, 0)) & (idx < g) if h_on >= 0 else np.zeros(T, bool)
            cohold = (idx >= g) & (idx < (rel if rel >= 0 else T))
            recv = idx >= ((rel if rel >= 0 else T) + 3)
            ov = np.r_[0, np.linalg.norm(np.diff(op[:, :3, 3], axis=0), axis=1)] * FPS
            wv = np.r_[0, np.linalg.norm(np.diff(wr, axis=0), axis=1)] * FPS
            pv = np.r_[0, np.linalg.norm(np.diff(q[:, :3].numpy(), axis=0), axis=1)] * FPS
            orot = rot_step_deg(op[:, :3, :3])
            frozen = np.r_[False, (mp[1:] - mp[:-1]).abs().max(1).values.numpy() == 0]
            moving = ov > 0.05
            nobody = ~hc & ~rcn
            hrpen, hrclose = hr_intersection(hv, rv, FACES[side], RING[side])
            r.update(
                h_on=h_on, release=rel, giver_len=int(giver.sum()), cohold_len=int(cohold.sum()),
                post_release=int(T - rel) if rel >= 0 else 0,
                # --- human <-> object
                h_never_touch=int(h_on < 0),
                h_far_giver_frac=frac(hgap > FAR, giver), h_far_giver_run=runs((hgap > FAR) & giver),
                h_far_giver_max_cm=float(hgap[giver].max() * 100) if giver.any() else 0.0,
                h_far_at_grasp_cm=float(hgap[min(g, T - 1)] * 100),
                float_giver=int((giver & moving & (hgap > FAR)).sum()),
                float_any=int((moving & nobody & (idx >= max(h_on, 0))).sum()), float_any_run=runs(moving & nobody & (idx >= max(h_on, 0))),
                h_static_moving=int((giver & moving & (wv < 0.01)).sum()), frozen=int(frozen.sum()),
                h_pen_p90_mm=float(np.percentile(hpen[giver], 90) * 1000) if giver.any() else 0.0,
                h_pen_max_mm=float(hpen[giver].max() * 1000) if giver.any() else 0.0,
                # --- robot <-> object
                r_touch_after_grasp=int(rcn[g:].any()) if g < T else 0,
                r_far_recv_frac=frac(rgap > FAR, recv), r_far_recv_run=runs((rgap > FAR) & recv),
                r_far_recv_max_cm=float(rgap[recv].max() * 100) if recv.any() else 0.0,
                float_recv=int((recv & moving & (rgap > FAR)).sum()),
                r_pen_p90_mm=float(np.percentile(rpen[recv], 90) * 1000) if recv.any() else 0.0,
                r_pen_max_mm=float(rpen[recv].max() * 1000) if recv.any() else 0.0,
                r_contact_before_grasp=int((rcn & (idx < g - 10)).sum()),
                # --- human <-> robot (closed MANO with the wrist cap from mano_collision would be stricter)
                hr_pen_max_mm=float(hrpen.max()), hr_pen_p90_mm=float(np.percentile(hrpen[hrclose], 90)) if hrclose.any() else 0.0,
                hr_pen_frames_5mm=int((hrpen > 5).sum()), hr_pen_frames_10mm=int((hrpen > 10).sum()), hr_close_frames=int(hrclose.sum()),
                # --- handover structure
                no_release=int(rel < 0), release_at_grasp=int(rel == g),
                h_touch_at_grasp=int(hc[min(g, T - 1)]),
                # --- tracking noise
                wrist_vmax=float(wv.max()), obj_vmax=float(ov.max()), palm_vmax=float(pv.max()),
                obj_rot_jump_deg=float(orot.max()), obj_rot_jumps_30=int((orot > 30).sum()),
                wrist_jumps_2ms=int((wv > 2.0).sum()), obj_jumps_2ms=int((ov > 2.0).sum()),
                sec=round(time.time() - t0, 2))
        except Exception as e:  # keep auditing other sequences
            r["error"] = repr(e)
        fo.write(json.dumps(r) + "\n"); fo.flush()
    print(f"subject {subj} done", flush=True)
