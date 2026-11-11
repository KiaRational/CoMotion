"""Refinement v2 of DexH2R human-hand + object tracks (robot = trusted reference). Changes vs refine.py
(from the independent review, see logs/optimizer_review.md):
 1. data term anchored to the RAW measurement (an optional init, e.g. CHOIR-GFM output, is only the starting point);
    anisotropic hand-translation noise (loose along the camera ray), robust Charbonnier penalties; guardrail flags
 2. object = one shared SE(3) offset per sequence (about the mesh centroid) + small smooth per-frame residual,
    with acceleration penalties on translation AND rotation
 3. rigid attachment: object fixed in the robot palm frame while the robot holds; robust (regrasp-tolerant)
    object-in-wrist constancy while the human holds
 4. anatomical contact: thumb pad + at least one opposing finger pad must touch (DexGraspNet contact vertices)
 5. finger prior: stronger closeness to measured finger pose + acceleration smoothing on finger/global rotation
 6. soft phases from RAW with hysteresis (enter <5 mm, exit >15 mm), loss weights ramped over 5 frames
 7. dense robot sampling for penetration; human-robot clearance in every frame where the hands are within 3 cm
 8. object SDF grid sized for <=2 mm voxels (cached by mesh hash); per-vertex-normalised losses; 2 stages + early stop
Output: same layout as refine.py (<side>_mano.pt, obj_pose.pt, qpos.pt, motion_info.yaml) + per-sequence metrics.
usage (cwd = DexH2R/GraspAndMotionet):
  python refine_v2.py <raw_root> <obj_dir> <mano_np_dir> <sdf_dir> <out_root> <metrics.jsonl> seq ...
  env INIT_ROOT=<dir>  start from that sequence's MANO (e.g. CHOIR GFM output); anchor stays on raw
"""
import hashlib, json, os, shutil, sys, time
from pathlib import Path

import numpy as np, open3d as o3d, torch, torch.nn.functional as F, trimesh
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
P = Path(os.environ.get("PCGML_ROOT", "/scratch/kghasemz/PCGML"))
CONTACT_IDX = json.load(open(P / "third_party/CHOIR/stage2_grasp_correction/DexGraspNet_table/grasp_generation/mano/contact_indices.json"))
TIPS = {"thumb": 745, "index": 317, "middle": 444, "ring": 556, "little": 673}
CFG = dict(iters_a=150, iters_b=300, lr=2e-3, voxel=0.002, grid_min=64, grid_max=192, pad=0.04,
           enter_mm=5.0, exit_mm=15.0, ramp=5, near_mm=30.0, hr_mm=5.0, sig_perp=8.0, sig_ray=20.0,
           guard_wrist_mm=120.0, guard_obj_mm=80.0, guard_obj_deg=35.0,
           w=dict(pen_h=30.0, pen_r=30.0, touch_h=2.0, touch_r=1.0, rigid_r=2.0, rigid_h=1.0, slide_h=2.0, hr=1.0,
                  data_j=30.0, data_pose=20.0, data_os=0.1, data_ot=0.2, data_or=0.2,
                  acc_j=0.05, acc_o=0.5, acc_or=0.5, acc_pose=50.0))


def charb(x, eps=1.0):  # robust (Charbonnier) penalty, x in natural units
    return torch.sqrt(x * x + eps * eps) - eps


# ---------------------------------------------------------------- object SDF (adaptive grid, cached by mesh hash)
def exact_sdf_fn(mesh):
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return lambda p: rc.compute_signed_distance(o3d.core.Tensor(np.asarray(p, np.float32)), nsamples=3).numpy()


class GridSDF:
    def __init__(self, mesh, cache_dir):
        lo = mesh.bounds[0] - CFG["pad"]; hi = mesh.bounds[1] + CFG["pad"]
        n = [int(np.clip(np.ceil((hi[i] - lo[i]) / CFG["voxel"]) + 1, CFG["grid_min"], CFG["grid_max"])) for i in range(3)]
        h = hashlib.md5(np.asarray(mesh.vertices, np.float32).tobytes() + np.asarray(mesh.faces, np.int64).tobytes()).hexdigest()[:10]
        f = cache_dir / f"sdf_{h}_{n[0]}x{n[1]}x{n[2]}.npz"
        if f.exists():
            vol = np.load(f)["vol"]
        else:
            axes = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
            Pg = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            vol = exact_sdf_fn(mesh)(Pg).reshape(n).astype(np.float32)
            cache_dir.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, vol=vol)
        self.vol = torch.tensor(vol).permute(2, 1, 0)[None, None]
        self.lo, self.hi = torch.tensor(lo, dtype=torch.float32), torch.tensor(hi, dtype=torch.float32)

    def __call__(self, p):
        sh = p.shape[:-1]
        pc = torch.max(torch.min(p, self.hi), self.lo)
        g = (2 * (pc - self.lo) / (self.hi - self.lo) - 1).reshape(1, -1, 1, 1, 3)
        d = F.grid_sample(self.vol, g, align_corners=True, padding_mode="border").reshape(sh)
        return d + (p - pc).norm(dim=-1)


# ---------------------------------------------------------------- helpers
def camera_position(seq):
    c = json.load(open(seq / "calibration" / "hand_arm_mesh_to_kinect_pcd_0.json"))["value0"]
    q, t = c["rotation"], c["translation"]
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return -R.T @ np.array([t["x"], t["y"], t["z"]])


def hysteresis(dmin_mm, enter, exit_):
    on, out = False, np.zeros(len(dmin_mm), bool)
    for i, d in enumerate(dmin_mm):
        on = (d < enter) if not on else (d < exit_)
        out[i] = on
    return out


def phases(dh_mm, dr_mm, g, T):
    """Human holding [h_on, rel), robot holding [r_on, T) from RAW signed distances with hysteresis."""
    ch = hysteresis(dh_mm, CFG["enter_mm"], CFG["exit_mm"])
    cr = hysteresis(dr_mm, CFG["enter_mm"], CFG["exit_mm"])
    h_on = int(np.argmax(ch)) if ch.any() else 0
    rel = next((i for i in range(min(g, T - 1), T) if not ch[i]), T)
    r_on = next((i for i in range(max(g - 5, 0), T) if cr[i]), min(g + 2, T - 1))
    return h_on, rel, r_on


def ramp_weights(T, lo, hi, n):
    w = np.zeros(T, np.float32)
    if hi > lo:
        w[lo:hi] = 1.0
        k = min(n, hi - lo)
        w[lo:lo + k] = np.arange(1, k + 1) / (k + 1)  # linear ramp-in over the first k frames
    return torch.tensor(w)


def contact_groups(mm_model):
    """Split the DexGraspNet contact vertices into thumb / 4 fingers / palm by nearest fingertip in the rest pose."""
    with torch.no_grad():
        v = mm_model(betas=torch.zeros(1, 10), global_orient=torch.zeros(1, 3), hand_pose=torch.zeros(1, 45),
                     transl=torch.zeros(1, 3)).vertices[0].numpy()
    idx = np.array(sorted(set(CONTACT_IDX)))
    tipv = np.stack([v[i] for i in TIPS.values()])
    d = np.linalg.norm(v[idx][:, None] - tipv[None], axis=-1)
    nearest, dist = d.argmin(1), d.min(1)
    groups = {name: idx[(nearest == k) & (dist < 0.035)] for k, name in enumerate(TIPS)}
    groups["palm"] = idx[dist >= 0.035]
    return groups


# ---------------------------------------------------------------- per-sequence refinement
def refine(seq_raw, seq_init, obj_dir, mano_dir, sdf_dir, out_root, hand):
    subj, obj_name, idx = seq_raw.parts[-3:]
    t0 = time.time()
    load = lambda d, f: torch.load(d / f, weights_only=False)  # noqa: E731
    q = load(seq_raw, "qpos.pt").float()
    side = "left" if (seq_raw / "left_mano.pt").exists() else "right"
    mp_raw = load(seq_raw, f"{side}_mano.pt").float()
    mp_init = load(seq_init, f"{side}_mano.pt").float() if seq_init is not None else mp_raw.clone()
    op_raw = load(seq_raw, "obj_pose.pt").float()
    g = int((seq_raw / "motion_info.yaml").read_text().split(":")[1]); T = op_raw.shape[0]
    mesh = trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh")
    sdf = GridSDF(mesh, sdf_dir)
    cen = torch.tensor(mesh.centroid, dtype=torch.float32)

    with torch.no_grad():
        lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
    rv_dense = torch.cat([v.cpu()[:, ::2] for v in lv], 1).float()
    rv_sparse = torch.cat([v.cpu()[:, ::6] for v in lv], 1).float()
    R_palm = axis_angle_to_matrix(q[:, 3:6]); t_palm = q[:, :3]

    mm_model = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T, flat_hand_mean=True)
    for p_ in mm_model.parameters():
        p_.requires_grad_(False)
    groups = contact_groups(mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45,
                                      batch_size=1, flat_hand_mean=True))
    betas = mp_raw[:, 51:].mean(0, keepdim=True).expand(T, -1)

    def mano_fwd(transl, orient, pose):
        o = mm_model(betas=betas, global_orient=orient, hand_pose=pose, transl=transl, return_tips=True)
        return o.vertices, o.joints

    def obj_pose(w_s, t_s, w_t, t_t):
        """World object pose = raw * centroid-centred correction (shared + per-frame residual)."""
        Rd = axis_angle_to_matrix(w_s)[None] @ axis_angle_to_matrix(w_t)        # [T,3,3] in object frame
        tau = t_s[None] + t_t
        R0, t0_ = op_raw[:, :3, :3], op_raw[:, :3, 3]
        R = R0 @ Rd
        t = t0_ + torch.einsum("tij,tj->ti", R0, cen - torch.einsum("tij,j->ti", Rd, cen) + tau)
        return R, t

    def to_obj(p, R, t):
        return torch.einsum("tni,tij->tnj", p - t[:, None], R)

    # ---- phases & references from RAW
    with torch.no_grad():
        hv_raw, hj_raw = mano_fwd(mp_raw[:, :3], mp_raw[:, 3:6], mp_raw[:, 6:51])
        R0, tt0 = op_raw[:, :3, :3], op_raw[:, :3, 3]
        dh_raw = sdf(to_obj(hv_raw, R0, tt0)).min(1).values.numpy() * 1000
        dr_raw = sdf(to_obj(rv_dense, R0, tt0)).min(1).values.numpy() * 1000
        hr_raw = torch.stack([torch.cdist(hv_raw[i], rv_sparse[i]).min() for i in range(T)]).numpy() * 1000
    h_on, rel, r_on = phases(dh_raw, dr_raw, g, T)
    w_h = ramp_weights(T, h_on, rel, CFG["ramp"])
    w_r = ramp_weights(T, r_on, T, CFG["ramp"])
    robot_only = torch.zeros(T, dtype=torch.bool); robot_only[max(rel + 3, r_on):] = True
    near = torch.tensor(hr_raw < CFG["near_mm"])
    cam = torch.tensor(camera_position(seq_raw), dtype=torch.float32)
    ray = hj_raw[:, 0] - cam; ray = ray / ray.norm(dim=-1, keepdim=True)          # [T,3] unit camera rays

    # ---- parameters (init from mp_init; data terms anchor to mp_raw / op_raw)
    p_ht = (mp_init[:, :3] - mp_raw[:, :3]).clone().requires_grad_(True)
    p_ho = (mp_init[:, 3:6] - mp_raw[:, 3:6]).clone().requires_grad_(True)
    p_hp = (mp_init[:, 6:51] - mp_raw[:, 6:51]).clone().requires_grad_(True)
    w_s = torch.zeros(3, requires_grad=True); t_s = torch.zeros(3, requires_grad=True)
    w_t = torch.zeros(T, 3, requires_grad=True); t_t = torch.zeros(T, 3, requires_grad=True)
    W = CFG["w"]; hist = []

    def losses(stage):
        R, t = obj_pose(w_s, t_s, w_t, t_t)
        hv, hj = mano_fwd(mp_raw[:, :3] + p_ht, mp_raw[:, 3:6] + p_ho, mp_raw[:, 6:51] + p_hp)
        dh = sdf(to_obj(hv, R, t)) * 1000
        dr = sdf(to_obj(rv_dense, R, t)) * 1000
        L = {}
        # v2.1: mean over the K deepest points (+ small all-vertex term) so localised penetration is not diluted
        topk = lambda pen, k: pen.topk(min(k, pen.shape[1]), dim=1).values.mean(1)  # noqa: E731
        ph, pr = F.relu(-dh) ** 2, F.relu(-dr) ** 2
        L["pen_h"] = (topk(ph, 32) + 0.1 * ph.mean(1)).mean()
        L["pen_r"] = (topk(pr, 32) + 0.1 * pr.mean(1)).mean()
        sm = lambda d, dim: -1.0 * torch.logsumexp(-d / 1.0, dim=dim)  # noqa: E731  (softmin, tau = 1 mm)
        d_thumb = sm(dh[:, groups["thumb"]].abs(), 1)
        d_fing = sm(torch.stack([sm(dh[:, groups[k]].abs(), 1) for k in ("index", "middle", "ring", "little")], 1), 1)
        L["touch_h"] = (w_h * (d_thumb ** 2 + d_fing ** 2)).sum() / w_h.sum().clamp(min=1)
        L["touch_r"] = (w_r * F.relu(sm(dr.abs(), 1) - 2.0) ** 2).sum() / w_r.sum().clamp(min=1)  # >2 mm only
        # rigid attachment: object pose in palm frame constant (robot), in wrist frame ~constant (human, robust)
        Rrel = torch.einsum("tji,tjk->tik", R_palm, R); trel = torch.einsum("tji,tj->ti", R_palm, t - t_palm)
        m = robot_only[1:] & robot_only[:-1]
        if m.any():
            dR = matrix_to_axis_angle(torch.einsum("tji,tjk->tik", Rrel[:-1], Rrel[1:])).norm(dim=-1)
            L["rigid_r"] = (((trel[1:] - trel[:-1]).norm(dim=-1) * 1000) ** 2 + torch.rad2deg(dR) ** 2)[m].mean()
        else:
            L["rigid_r"] = dh.sum() * 0
        Rw = axis_angle_to_matrix(mp_raw[:, 3:6] + p_ho)
        hrel = torch.einsum("tji,tj->ti", Rw, t - hj[:, 0]) * 1000
        mh = (w_h[1:] > 0) & (w_h[:-1] > 0)
        L["rigid_h"] = charb((hrel[1:] - hrel[:-1]).norm(dim=-1), 2.0)[mh].mean() if mh.any() else dh.sum() * 0
        # v2.1: contact-pad sliding - pad vertices currently within 5 mm of the surface (re-detected every
        # iteration, mask detached) must not move in the object frame between consecutive holding frames
        pads = torch.as_tensor(np.concatenate([groups[k] for k in groups]))
        hl = to_obj(hv[:, pads], R, t) * 1000
        incont = (dh[:, pads].detach().abs() < 5.0)
        ms = incont[1:] & incont[:-1] & mh[:, None]
        L["slide_h"] = charb((hl[1:] - hl[:-1]).norm(dim=-1), 1.0)[ms].mean() if ms.any() else dh.sum() * 0
        if near.any():
            dd = torch.cdist(hv[near] * 1000, rv_sparse[near] * 1000).min(-1).values
            L["hr"] = (F.relu(CFG["hr_mm"] - dd) ** 2).mean(1).mean()
        else:
            L["hr"] = dh.sum() * 0
        # data terms anchored to RAW (anisotropic along the camera ray), robust
        dj = (hj - hj_raw) * 1000
        along = torch.einsum("tnj,tj->tn", dj, ray)
        perp = dj - along[..., None] * ray[:, None]
        L["data_j"] = charb(torch.sqrt((perp ** 2).sum(-1) / CFG["sig_perp"] ** 2 + along ** 2 / CFG["sig_ray"] ** 2 + 1e-9), 1.0).mean()
        L["data_pose"] = (p_hp ** 2).sum(-1).mean()
        L["data_os"] = (t_s * 1000).pow(2).sum() + torch.rad2deg(w_s).pow(2).sum()
        L["data_ot"] = (t_t * 1000).pow(2).sum(-1).mean()
        L["data_or"] = torch.rad2deg(w_t).pow(2).sum(-1).mean()
        acc = lambda x: x[2:] - 2 * x[1:-1] + x[:-2]  # noqa: E731
        L["acc_j"] = (acc(hj) * 1000).pow(2).sum(-1).mean()
        L["acc_o"] = (acc(t) * 1000).pow(2).sum(-1).mean()
        L["acc_or"] = torch.rad2deg(acc(w_t)).pow(2).sum(-1).mean()
        L["acc_pose"] = acc(torch.cat([p_ho, p_hp], 1)).pow(2).sum(-1).mean()
        if stage == "a":  # stage A: global hand + shared object offset only
            for k in ("touch_h", "rigid_h"):
                L[k] = L[k] * 0.5
        return L, (R, t, hv, hj)

    for stage, iters, params in (("a", CFG["iters_a"], [p_ht, p_ho, w_s, t_s]),
                                 ("b", CFG["iters_b"], [p_ht, p_ho, p_hp, w_s, t_s, w_t, t_t])):
        opt = torch.optim.Adam(params, lr=CFG["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=CFG["lr"] * 0.05)
        prev = None
        for it in range(iters):
            L, _ = losses(stage)
            loss = sum(W[k] * v for k, v in L.items())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if it % 50 == 0 or it == iters - 1:
                hist.append({"stage": stage, "it": it, "loss": round(float(loss), 3), **{k: round(float(v), 4) for k, v in L.items()}})
            if it % 25 == 0:  # early stop on relative loss change
                if prev is not None and abs(prev - float(loss)) / max(abs(prev), 1e-9) < 1e-4:
                    break
                prev = float(loss)

    with torch.no_grad():
        L, (R, t, hv, hj) = losses("b")
        mp = mp_raw.clone()
        mp[:, :3] += p_ht; mp[:, 3:6] += p_ho; mp[:, 6:51] += p_hp; mp[:, 51:] = betas
        op = op_raw.clone(); op[:, :3, :3] = R; op[:, :3, 3] = t
        wrist_shift = (hj[:, 0] - hj_raw[:, 0]).norm(dim=-1) * 1000
        obj_shift = (t - tt0).norm(dim=-1) * 1000
        obj_rot = torch.rad2deg(matrix_to_axis_angle(torch.einsum("tji,tjk->tik", R0, R)).norm(dim=-1))
    # guardrail on p95 (not max): removing a few frames of raw ICP jitter is a legitimate, local correction
    guard = {"wrist_p95_mm": float(torch.quantile(wrist_shift, 0.95)), "obj_p95_mm": float(torch.quantile(obj_shift, 0.95)),
             "obj_rot_p95_deg": float(torch.quantile(obj_rot, 0.95)), "obj_max_mm": float(obj_shift.max()),
             "obj_rot_max_deg": float(obj_rot.max()),
             "shared_offset_mm": float(t_s.norm() * 1000), "shared_offset_deg": float(torch.rad2deg(w_s.norm()))}
    guard["flag"] = bool(guard["wrist_p95_mm"] > CFG["guard_wrist_mm"] or guard["obj_p95_mm"] > CFG["guard_obj_mm"]
                         or guard["obj_rot_p95_deg"] > CFG["guard_obj_deg"])
    out = out_root / subj / obj_name / idx; out.mkdir(parents=True, exist_ok=True)
    torch.save(mp, out / f"{side}_mano.pt"); torch.save(op, out / "obj_pose.pt")
    for f in ("qpos.pt", "motion_info.yaml"):
        shutil.copy(seq_raw / f, out / f)
    shutil.copytree(seq_raw / "calibration", out / "calibration", dirs_exist_ok=True)
    rec = {"seq": f"{subj}/{obj_name}/{idx}", "side": side, "T": T, "phases": {"h_on": h_on, "rel": rel, "r_on": r_on},
           "contact_groups": {k: len(v) for k, v in groups.items()}, "guard": guard,
           "final": {k: round(float(v), 4) for k, v in L.items()}, "hist": hist, "sec": round(time.time() - t0, 1),
           "init": str(seq_init) if seq_init is not None else "raw"}
    json.dump(rec, open(out / "refine_v2.json", "w"))
    return rec


def main():
    raw_root, obj_dir, mano_dir, sdf_dir, out_root, mfile = map(Path, sys.argv[1:7])
    init_root = Path(os.environ["INIT_ROOT"]) if os.environ.get("INIT_ROOT") else None
    hand = get_e3m5_handmodel("cpu")
    todo = []
    for a in sys.argv[7:]:
        todo += [a] if "/" in a else sorted("/".join(p.parent.parts[-3:]) for p in (raw_root / a).glob("*/*/qpos.pt"))
    for s in todo:
        if (out_root / s / "refine_v2.json").exists():
            continue
        si = init_root / s if init_root is not None and (init_root / s / "gfm_offsets.json").exists() else None
        if init_root is not None and si is None:
            print(f"{s}: no init found in {init_root}; starting from raw", flush=True)
        try:
            rec = refine(raw_root / s, si, obj_dir, mano_dir, sdf_dir, out_root, hand)
            if rec["guard"]["flag"] and si is not None:
                # fallback: GFM start flagged -> re-run from raw into a temp dir, keep whichever moves the wrist less
                tmp = out_root.parent / (out_root.name + "_rawfallback_tmp")
                rec2 = refine(raw_root / s, None, obj_dir, mano_dir, sdf_dir, tmp, hand)
                better = (not rec2["guard"]["flag"]) or rec2["guard"]["wrist_p95_mm"] < rec["guard"]["wrist_p95_mm"]
                if better:
                    shutil.rmtree(out_root / s); shutil.move(str(tmp / s), str(out_root / s)); rec = rec2
                    rec["fallback_from_gfm"] = True
                    json.dump(rec, open(out_root / s / "refine_v2.json", "w"))
                shutil.rmtree(tmp / s, ignore_errors=True)
                print(f"{s}: GFM start flagged -> raw fallback {'kept' if better else 'rejected'}", flush=True)
        except Exception as e:
            print(f"{s}: FAILED {e!r}", flush=True); continue
        gd = rec["guard"]
        print(f"{s:36s} {rec['sec']:5.0f}s phases {rec['phases']} | wrist p95 {gd['wrist_p95_mm']:.1f} mm, obj {gd['obj_max_mm']:.1f} mm "
              f"{gd['obj_rot_max_deg']:.1f} deg{'  FLAG' if gd['flag'] else ''} | final pen_h {rec['final']['pen_h']:.2f} pen_r {rec['final']['pen_r']:.2f}", flush=True)
        with open(mfile, "a") as f:
            f.write(json.dumps({k: v for k, v in rec.items() if k != "hist"}) + "\n")


if __name__ == "__main__":
    main()
