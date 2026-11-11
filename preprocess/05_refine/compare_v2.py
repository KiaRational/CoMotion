"""Evaluation v2 (after the independent review): stricter, less circular metrics for refined DexH2R tracks.

Windows come from RAW with the audit's rule (2 cm contact; giver = [h_on, grasp), robot-only = [release+3, T)),
which differs from refine_v2's hysteresis windows, and are shared by every method.
Per method:
  pen_h_med/p90   human penetration (mm) in giver frames            pen_r_p90  robot penetration, dense robot surface
  notouch         giver frames where the hand is >5 mm from the object
  tips_true       fingertips with -3 mm < d < 8 mm (touching, not buried), median over giver frames
  opposition      fraction of giver frames with thumb tip AND >=1 other fingertip touching (as tips_true)
  slide           motion of the 50 closest hand vertices in the object frame (mm/frame), giver frames
  palm_drift      object pose change in the robot palm frame, robot-only frames (mm/frame and deg/frame)
  wrist_drift     object position change in the MANO wrist frame, giver frames (mm/frame)
  obj_ang_jit     object angular acceleration (deg/frame^2, median over all frames); obj_lin_jit (mm/frame^2)
  hand_jit        hand vertex acceleration (mm/frame^2)
  wrist_shift_p95 / obj_shift_p95 (mm) / obj_rot_p95 (deg)   distance from the raw measurement
usage (cwd = DexH2R/GraspAndMotionet, dexviz env):
  python compare_v2.py <raw_root> <obj_dir> <mano_np_dir> <out.json> name=dir [name=dir ...] -- seq ...
"""
import json, sys
from pathlib import Path
import numpy as np, open3d as o3d, torch, trimesh
from scipy.spatial.transform import Rotation as Rot

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

args = sys.argv[1:]
cut = args.index("--")
raw_root, obj_dir, mano_dir, out = map(Path, args[:4])
methods_dirs = dict(a.split("=", 1) for a in args[4:cut])
seqs = args[cut + 1:]
TIPS = [745, 317, 444, 556, 673]
hand = get_e3m5_handmodel("cpu")
load = lambda p: torch.load(p, weights_only=False)  # noqa: E731


def sdf_fn(mesh):
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return lambda p: rc.compute_signed_distance(o3d.core.Tensor(np.asarray(p, np.float32)), nsamples=3).numpy()


def mano_out(side, mp, T, mano_dir=mano_dir):
    m = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T, flat_hand_mean=True)
    b = mp[:, 51:].mean(0, keepdim=True).expand(T, -1)
    with torch.no_grad():
        o = m(betas=b, global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
    return o.vertices.numpy().astype(np.float64), o.joints.numpy().astype(np.float64)


def med(x):
    return float(np.median(x)) if len(x) else 0.0


rows = []
for s in seqs:
    seq = raw_root / s
    subj, obj_name, idx = seq.parts[-3:]
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    q = load(seq / "qpos.pt").float(); g = int((seq / "motion_info.yaml").read_text().split(":")[1])
    op0 = load(seq / "obj_pose.pt").float().numpy().astype(np.float64); mp0 = load(seq / f"{side}_mano.pt").float(); T = len(op0)
    sdf = sdf_fn(trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh"))
    with torch.no_grad():
        lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
    rv = torch.cat([v.cpu()[:, ::2] for v in lv], 1).numpy().astype(np.float64)
    Rp = Rot.from_rotvec(q[:, 3:6].numpy()).as_matrix(); tp = q[:, :3].numpy().astype(np.float64)
    hv0, hj0 = mano_out(side, mp0, T)
    signed = lambda pts, op: np.stack([sdf((pts[i] - op[i, :3, 3]) @ op[i, :3, :3]) for i in range(T)])  # noqa: E731
    d0 = signed(hv0, op0).min(1)
    c = d0 < 0.02
    h_on = int(np.argmax(c)) if c.any() else 0
    aft = np.where(~c[g:])[0]; rel = int(g + aft[0]) if len(aft) else T
    giver = np.zeros(T, bool); giver[h_on:g] = True
    ronly = np.zeros(T, bool); ronly[min(rel + 3, T):] = True
    r = {"seq": s, "side": side, "T": T, "windows": [h_on, g, rel], "methods": {}}
    srcs = {"raw": (mp0, op0)}
    for name, d in methods_dirs.items():
        p = Path(d) / s
        if (p / f"{side}_mano.pt").exists():
            srcs[name] = (load(p / f"{side}_mano.pt").float(), load(p / "obj_pose.pt").float().numpy().astype(np.float64))
    for name, (mp, op) in srcs.items():
        hv, hj = mano_out(side, mp, T)
        dH = signed(hv, op); dR = signed(rv, op)
        penh = np.maximum(-dH.min(1), 0) * 1000; penr = np.maximum(-dR.min(1), 0) * 1000
        tipd = dH[:, TIPS] * 1000
        tip_ok = (tipd > -3) & (tipd < 8)
        hl = np.einsum("tni,tij->tnj", hv - op[:, None, :3, 3], op[:, :3, :3])
        slide = [np.linalg.norm(hl[i + 1, np.argsort(np.abs(dH[i]))[:50]] - hl[i, np.argsort(np.abs(dH[i]))[:50]], axis=1).mean() * 1000
                 for i in np.where(giver[:-1] & giver[1:])[0]]
        # object in robot palm frame / in MANO wrist frame
        Rrel = np.einsum("tji,tjk->tik", Rp, op[:, :3, :3]); trel = np.einsum("tji,tj->ti", Rp, op[:, :3, 3] - tp)
        mr = ronly[1:] & ronly[:-1]
        pd_mm = np.linalg.norm(np.diff(trel, axis=0), axis=1)[mr] * 1000
        pd_deg = np.degrees(Rot.from_matrix(np.einsum("tji,tjk->tik", Rrel[:-1], Rrel[1:])).magnitude())[mr]
        Rw = Rot.from_rotvec(mp[:, 3:6].numpy()).as_matrix()
        wrel = np.einsum("tji,tj->ti", Rw, op[:, :3, 3] - hj[:, 0])
        mh = giver[1:] & giver[:-1]
        wd = np.linalg.norm(np.diff(wrel, axis=0), axis=1)[mh] * 1000
        rv_ = Rot.from_matrix(op[:, :3, :3]).as_rotvec()
        ang = np.degrees(np.linalg.norm(rv_[2:] - 2 * rv_[1:-1] + rv_[:-2], axis=1))
        lin = np.linalg.norm(op[2:, :3, 3] - 2 * op[1:-1, :3, 3] + op[:-2, :3, 3], axis=1) * 1000
        hjit = np.linalg.norm(hv[2:] - 2 * hv[1:-1] + hv[:-2], axis=-1).mean(-1) * 1000
        r["methods"][name] = {
            "pen_h_med": med(penh[giver]), "pen_h_p90": float(np.percentile(penh[giver], 90)) if giver.any() else 0.0,
            "pen_r_p90": float(np.percentile(penr[ronly], 90)) if ronly.any() else 0.0,
            "notouch": float((dH.min(1)[giver] > 0.005).mean()) if giver.any() else 0.0,
            "tips_true": med(tip_ok[giver].sum(1)), "opposition": float((tip_ok[giver, 0] & tip_ok[giver, 1:].any(1)).mean()) if giver.any() else 0.0,
            "slide": med(slide), "palm_drift_mm": med(pd_mm), "palm_drift_deg": med(pd_deg), "wrist_drift_mm": med(wd),
            "obj_ang_jit": med(ang), "obj_lin_jit": med(lin), "hand_jit": med(hjit),
            "wrist_shift_p95": float(np.percentile(np.linalg.norm(hj[:, 0] - hj0[:, 0], axis=1) * 1000, 95)),
            "obj_shift_p95": float(np.percentile(np.linalg.norm(op[:, :3, 3] - op0[:, :3, 3], axis=1) * 1000, 95)),
            "obj_rot_p95": float(np.percentile(np.degrees(Rot.from_matrix(np.einsum("tji,tjk->tik", op0[:, :3, :3], op[:, :3, :3])).magnitude()), 95)),
        }
    rows.append(r)
    print(s, " | ".join(f"{k}: pen {v['pen_h_p90']:.1f}/{v['pen_r_p90']:.1f} tips {v['tips_true']:.0f} opp {v['opposition']:.2f} "
                        f"slide {v['slide']:.1f} palm {v['palm_drift_mm']:.1f}mm/{v['palm_drift_deg']:.1f}deg angjit {v['obj_ang_jit']:.2f} "
                        f"shift {v['wrist_shift_p95']:.0f}/{v['obj_shift_p95']:.0f}mm/{v['obj_rot_p95']:.1f}deg" for k, v in r["methods"].items()), flush=True)
json.dump(rows, open(out, "w"), indent=1)
