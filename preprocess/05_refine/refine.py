"""Optimization-based refinement of DexH2R human-hand + object tracks (robot kept fixed as the trusted reference).

Per sequence, all frames jointly. Variables:
  object: per-frame 6-DoF correction (dr axis-angle about the object origin, dt translation)
  human : per-frame MANO translation, global-orient, and 45-D finger axis-angle offsets (betas fixed)
Losses (distances in mm):
  pen_h, pen_r   human / robot vertices inside the object (object SDF grid, differentiable)
  touch_h        while the human holds: the hand's closest vertex must lie on the surface
  touch_r        while the robot holds: same for the robot (this is what moves the object onto the robot grasp)
  cand_h/cand_r  vertices that started near the surface in holding frames are pulled onto it
  stab_h/stab_r  holding hand must not slide on the object (contact vertices fixed in the object frame)
  hr             human hand must not intersect the robot hand during co-holding
  data_*         stay close to the measurements (joints, object pose, finger offsets)
  smooth         acceleration of human joints and object translation
Outputs refined {side}_mano.pt / obj_pose.pt (+ unchanged qpos.pt, motion_info.yaml) in the same format, and metrics.

usage (cwd = DexH2R/GraspAndMotionet):
  python refine.py <motion_root> <obj_dir> <mano_np_dir> <sdf_cache_dir> <out_root> <metrics.jsonl> seq...
"""
import json, shutil, sys, time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from pytorch3d.transforms import axis_angle_to_matrix

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

torch.set_num_threads(8)
DEV = "cpu"
TIPS = [745, 317, 444, 556, 673]
CFG = dict(iters=400, lr=2e-3, grid=96, pad=0.04, contact_mm=20.0, cand_mm=10.0, hr_mm=5.0,
           w=dict(pen_h=1.0, pen_r=1.0, touch_h=2.0, touch_r=2.0, cand_h=0.2, cand_r=0.2, stab_h=2.0, stab_r=2.0,
                  hr=1.0, data_j=0.02, data_ot=0.05, data_or=0.05, data_pose=5.0, smooth=0.05))


# ---------------------------------------------------------------- object SDF
def exact_sdf_fn(mesh):
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                     o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return lambda p: rc.compute_signed_distance(o3d.core.Tensor(np.asarray(p, np.float32)), nsamples=3).numpy()


class GridSDF:
    """Signed distance (m, positive outside) on a regular grid in the object frame; trilinear + outside-box extension."""

    def __init__(self, mesh, cache: Path, n, pad):
        if cache.exists():
            z = np.load(cache); vol, lo, hi = z["vol"], z["lo"], z["hi"]
        else:
            lo = mesh.bounds[0] - pad; hi = mesh.bounds[1] + pad
            axes = [np.linspace(lo[i], hi[i], n) for i in range(3)]
            P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            vol = exact_sdf_fn(mesh)(P).reshape(n, n, n).astype(np.float32)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, vol=vol, lo=lo, hi=hi)
        self.vol = torch.tensor(vol).permute(2, 1, 0)[None, None].to(DEV)  # [1,1,Z,Y,X]
        self.lo = torch.tensor(lo, dtype=torch.float32, device=DEV)
        self.hi = torch.tensor(hi, dtype=torch.float32, device=DEV)

    def __call__(self, p):
        sh = p.shape[:-1]
        pc = torch.max(torch.min(p, self.hi), self.lo)
        g = (2 * (pc - self.lo) / (self.hi - self.lo) - 1).reshape(1, -1, 1, 1, 3)
        d = F.grid_sample(self.vol, g, align_corners=True, padding_mode="border").reshape(sh)
        return d + (p - pc).norm(dim=-1)


# ---------------------------------------------------------------- helpers
def to_obj(p, R, t):
    """world points p [T,N,3] -> object frame given object pose R [T,3,3], t [T,3]."""
    return torch.einsum("tni,tij->tnj", p - t[:, None], R)


def softmin(x, tau, dim=-1):
    return -tau * torch.logsumexp(-x / tau, dim=dim)


def phases(dh, g, T, contact):
    c = dh < contact
    h_on = int(np.argmax(c)) if c.any() else 0
    after = np.where(~c[g:])[0]
    rel = int(g + after[0]) if len(after) else T
    hold_h = np.zeros(T, bool); hold_h[h_on:rel] = True
    hold_r = np.zeros(T, bool); hold_r[min(g + 2, T - 1):] = True
    return h_on, rel, hold_h, hold_r


def metrics(hv, rv, R, t, sdf_exact, hold_h, hold_r, co):
    """Exact-SDF evaluation (numpy). hv [T,778,3], rv [T,Nr,3], R [T,3,3], t [T,3]."""
    T = len(t)
    dh = [sdf_exact(((hv[i] - t[i]) @ R[i])) for i in range(T)]
    dr = [sdf_exact(((rv[i] - t[i]) @ R[i])) for i in range(T)]
    pen_h = np.array([max(-d.min(), 0) for d in dh]) * 1000
    pen_r = np.array([max(-d.min(), 0) for d in dr]) * 1000
    gap_h = np.array([max(d.min(), 0) for d in dh]) * 1000          # >0: hand not touching
    gap_r = np.array([max(d.min(), 0) for d in dr]) * 1000
    tips = np.array([(np.abs(d[TIPS]) < 0.008).sum() for d in dh])
    # sliding: motion of the 50 closest-to-surface hand vertices in the object frame between holding frames
    hl = (hv - t[:, None]) @ R
    slide = []
    for i in np.where(hold_h[:-1] & hold_h[1:])[0]:
        idx = np.argsort(np.abs(dh[i]))[:50]
        slide.append(np.linalg.norm(hl[i + 1, idx] - hl[i, idx], axis=1).mean() * 1000)
    f = lambda a, m: float(np.median(a[m])) if m.any() else 0.0  # noqa: E731
    p90 = lambda a, m: float(np.percentile(a[m], 90)) if m.any() else 0.0  # noqa: E731
    return {"pen_h_med": f(pen_h, hold_h), "pen_h_p90": p90(pen_h, hold_h),
            "pen_r_med": f(pen_r, hold_r), "pen_r_p90": p90(pen_r, hold_r),
            "notouch_h": float((gap_h[hold_h] > 5).mean()) if hold_h.any() else 0.0,
            "notouch_r": float((gap_r[hold_r] > 5).mean()) if hold_r.any() else 0.0,
            "tips_h_med": f(tips.astype(float), hold_h),
            "slide_h_mm": float(np.median(slide)) if slide else 0.0}


# ---------------------------------------------------------------- main per-sequence refinement
def refine(seq, obj_dir, mano_dir, sdf_dir, out_root, hand):
    subj, obj_name, idx = seq.parts[-3:]
    t0 = time.time()
    load = lambda f: torch.load(seq / f, weights_only=False)  # noqa: E731
    q = load("qpos.pt").float()
    op0 = load("obj_pose.pt").float()
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mp0 = load(f"{side}_mano.pt").float()
    g = int((seq / "motion_info.yaml").read_text().split(":")[1])
    T = op0.shape[0]

    mesh = trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh")
    sdf = GridSDF(mesh, sdf_dir / f"{obj_name}_{CFG['grid']}.npz", CFG["grid"], CFG["pad"])
    sdf_exact = exact_sdf_fn(mesh)

    with torch.no_grad():
        lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
    rv = torch.cat([v.cpu()[:, ::6] for v in lv], dim=1).float()  # robot surface samples, fixed [T,Nr,3]

    mm_model = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T,
                         flat_hand_mean=True)
    for p in mm_model.parameters():
        p.requires_grad_(False)
    betas = mp0[:, 51:].mean(0, keepdim=True).expand(T, -1)  # shape is constant per subject; remove jitter

    def mano_fwd(transl, orient, pose):
        o = mm_model(betas=betas, global_orient=orient, hand_pose=pose, transl=transl, return_tips=True)
        return o.vertices, o.joints

    R0, tt0 = op0[:, :3, :3], op0[:, :3, 3]
    with torch.no_grad():
        hv0, hj0 = mano_fwd(mp0[:, :3], mp0[:, 3:6], mp0[:, 6:51])
        dh0 = sdf(to_obj(hv0, R0, tt0))                      # [T,778]
        dr0 = sdf(to_obj(rv, R0, tt0))                       # [T,Nr]
    h_on, rel, hold_h, hold_r = phases(dh0.min(1).values.numpy(), g, T, CFG["contact_mm"] / 1000)
    co = hold_h & hold_r
    Hh, Hr = torch.tensor(hold_h), torch.tensor(hold_r)
    cand_h = (dh0.abs() < CFG["cand_mm"] / 1000) & Hh[:, None]
    cand_r = (dr0.abs() < CFG["cand_mm"] / 1000) & Hr[:, None]

    before = metrics(hv0.numpy(), rv.numpy(), R0.numpy(), tt0.numpy(), sdf_exact, hold_h, hold_r, co)

    # ---- parameters
    d_ot = torch.zeros(T, 3, requires_grad=True); d_or = torch.zeros(T, 3, requires_grad=True)
    d_ht = torch.zeros(T, 3, requires_grad=True); d_ho = torch.zeros(T, 3, requires_grad=True)
    d_hp = torch.zeros(T, 45, requires_grad=True)
    opt = torch.optim.Adam([d_ot, d_or, d_ht, d_ho, d_hp], lr=CFG["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG["iters"], eta_min=CFG["lr"] * 0.05)
    w = CFG["w"]
    hist = []
    for it in range(CFG["iters"]):
        R = axis_angle_to_matrix(d_or) @ R0
        t = tt0 + d_ot
        hv, hj = mano_fwd(mp0[:, :3] + d_ht, mp0[:, 3:6] + d_ho, mp0[:, 6:51] + d_hp)
        dh = sdf(to_obj(hv, R, t)) * 1000                    # mm
        dr = sdf(to_obj(rv, R, t)) * 1000
        L = {}
        L["pen_h"] = F.relu(-dh).pow(2).sum(1).mean()
        L["pen_r"] = F.relu(-dr).pow(2).sum(1).mean()
        L["touch_h"] = softmin(dh.abs(), 1.0)[Hh].pow(2).mean() if Hh.any() else dh.sum() * 0
        L["touch_r"] = softmin(dr.abs(), 1.0)[Hr].pow(2).mean() if Hr.any() else dr.sum() * 0
        L["cand_h"] = F.relu(dh[cand_h]).pow(2).mean() if cand_h.any() else dh.sum() * 0
        L["cand_r"] = F.relu(dr[cand_r]).pow(2).mean() if cand_r.any() else dr.sum() * 0
        # sliding in the object frame (mm), only for vertices that are candidates in both frames
        hl = to_obj(hv, R, t) * 1000
        rl = to_obj(rv, R, t) * 1000
        mh = cand_h[1:] & cand_h[:-1]; mr = cand_r[1:] & cand_r[:-1]
        L["stab_h"] = (hl[1:] - hl[:-1]).norm(dim=-1)[mh].pow(2).mean() if mh.any() else dh.sum() * 0
        L["stab_r"] = (rl[1:] - rl[:-1]).norm(dim=-1)[mr].pow(2).mean() if mr.any() else dr.sum() * 0
        if co.any():
            dd = torch.cdist(hv[co] * 1000, rv[co] * 1000).min(-1).values
            L["hr"] = F.relu(CFG["hr_mm"] - dd).pow(2).sum(1).mean()
        else:
            L["hr"] = dh.sum() * 0
        L["data_j"] = ((hj - hj0) * 1000).pow(2).sum(-1).mean()
        L["data_ot"] = (d_ot * 1000).pow(2).sum(-1).mean()
        L["data_or"] = torch.rad2deg(d_or).pow(2).sum(-1).mean()
        L["data_pose"] = d_hp.pow(2).sum(-1).mean()
        acc_j = (hj[2:] - 2 * hj[1:-1] + hj[:-2]) * 1000
        acc_o = (t[2:] - 2 * t[1:-1] + t[:-2]) * 1000
        L["smooth"] = acc_j.pow(2).sum(-1).mean() + acc_o.pow(2).sum(-1).mean()
        loss = sum(w[k] * v for k, v in L.items())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 100 == 0 or it == CFG["iters"] - 1:
            hist.append({"it": it, "loss": float(loss), **{k: round(float(v), 3) for k, v in L.items()}})

    with torch.no_grad():
        R = axis_angle_to_matrix(d_or) @ R0; t = tt0 + d_ot
        mp = mp0.clone()
        mp[:, :3] += d_ht; mp[:, 3:6] += d_ho; mp[:, 6:51] += d_hp; mp[:, 51:] = betas
        hv, hj = mano_fwd(mp[:, :3], mp[:, 3:6], mp[:, 6:51])
        op = op0.clone(); op[:, :3, :3] = R; op[:, :3, 3] = t
    after = metrics(hv.numpy(), rv.numpy(), R.numpy(), t.numpy(), sdf_exact, hold_h, hold_r, co)
    dev = {"joint_shift_mm_med": float(((hj - hj0).norm(dim=-1) * 1000).median()),
           "joint_shift_mm_p95": float(torch.quantile((hj - hj0).norm(dim=-1).flatten() * 1000, 0.95)),
           "obj_shift_mm_med": float((d_ot.norm(dim=-1) * 1000).median()),
           "obj_shift_mm_max": float((d_ot.norm(dim=-1) * 1000).max()),
           "obj_rot_deg_med": float(torch.rad2deg(d_or.norm(dim=-1)).median())}

    out = out_root / subj / obj_name / idx
    out.mkdir(parents=True, exist_ok=True)
    torch.save(mp, out / f"{side}_mano.pt"); torch.save(op, out / "obj_pose.pt")
    for f in ("qpos.pt", "motion_info.yaml"):
        shutil.copy(seq / f, out / f)
    rec = {"seq": f"{subj}/{obj_name}/{idx}", "T": T, "side": side, "grasp": g, "h_on": h_on, "release": rel,
           "before": before, "after": after, "deviation": dev, "hist": hist, "sec": round(time.time() - t0, 1)}
    return rec


def main():
    root, obj_dir, mano_dir, sdf_dir, out_root, mfile = map(Path, sys.argv[1:7])
    hand = get_e3m5_handmodel("cpu")
    for s in sys.argv[7:]:
        rec = refine(root / s, obj_dir, mano_dir, sdf_dir, out_root, hand)
        b, a, d = rec["before"], rec["after"], rec["deviation"]
        print(f"{rec['seq']:42s} {rec['sec']:5.0f}s | human pen med {b['pen_h_med']:5.1f}->{a['pen_h_med']:5.1f} "
              f"p90 {b['pen_h_p90']:5.1f}->{a['pen_h_p90']:5.1f} | robot pen med {b['pen_r_med']:5.1f}->{a['pen_r_med']:5.1f} "
              f"| tips {b['tips_h_med']:.0f}->{a['tips_h_med']:.0f} | notouch_h {b['notouch_h']:.2f}->{a['notouch_h']:.2f} "
              f"| slide {b['slide_h_mm']:.1f}->{a['slide_h_mm']:.1f} | shift joints {d['joint_shift_mm_med']:.1f} mm, "
              f"obj {d['obj_shift_mm_med']:.1f} mm {d['obj_rot_deg_med']:.1f} deg", flush=True)
        with open(mfile, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
