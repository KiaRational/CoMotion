"""Which MANO interpretation gives physically plausible grasps? And how good is the object pose?

For each sequence, over frames where only the human holds the object, compare hand-pose readings:
  aa_flat   : 45 numbers = axis-angle, flat mean            (what the official viz does)
  aa_mean   : 45 numbers = axis-angle + MANO mean pose
  pca_flat  : 45 numbers = PCA coefficients, flat mean
  pca_mean  : 45 numbers = PCA coefficients + mean pose
  aa_flat_lfix : aa_flat with the known MANO_LEFT shapedirs x-sign fix (left hands only)
Metrics per frame: max penetration depth into the object (mm), # fingertips within 10 mm of the surface,
min hand-object distance. Also robot penetration over frames where only the robot holds the object
(robot kinematics come from encoders, so this isolates object-pose error).
usage (cwd = DexH2R/GraspAndMotionet): python hand_plausibility.py <motion_root> <obj_dir> <mano_np_dir> <out_json> seq...
"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch, trimesh, open3d as o3d

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

root, obj_dir, mano_dir, out = map(Path, sys.argv[1:5])
TIPS = [745, 317, 444, 556, 673]  # MANO fingertip vertices: thumb, index, middle, ring, little
hand = get_e3m5_handmodel("cpu")
raw = {s: pickle.load(open(mano_dir / f"MANO_{s.upper()}.pkl", "rb")) for s in ("left", "right")}


def mano_verts(side, mp, variant):
    T = mp.shape[0]
    m = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T,
                  flat_hand_mean=True)
    if variant.endswith("lfix") and side == "left":
        m.shapedirs[:, 0, :] *= -1
    pose = mp[:, 6:51]
    if variant.startswith("pca"):
        pose = pose @ torch.tensor(np.asarray(raw[side]["hands_components"]), dtype=torch.float32)
    if "mean" in variant:
        pose = pose + torch.tensor(np.asarray(raw[side]["hands_mean"]), dtype=torch.float32)
    with torch.no_grad():
        return m(betas=mp[:, 51:], global_orient=mp[:, 3:6], hand_pose=pose, transl=mp[:, :3]).vertices.numpy()


def signed_depth_fn(obj_mesh):
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(np.asarray(obj_mesh.vertices, np.float32)),
                     o3d.core.Tensor(np.asarray(obj_mesh.faces, np.uint32)))
    # positive = inside the object
    return lambda p: -rc.compute_signed_distance(o3d.core.Tensor(p.astype(np.float32)), nsamples=3).numpy()


def to_obj(v, pose):
    inv = np.linalg.inv(pose)
    return v @ inv[:3, :3].T + inv[:3, 3]


VARIANTS = ["aa_flat", "aa_mean", "pca_flat", "pca_mean", "aa_flat_lfix"]
rows = []
for s in sys.argv[5:]:
    seq = root / s
    obj_name = seq.parent.name
    load = lambda f: torch.load(seq / f, weights_only=False)  # noqa: E731
    q = load("qpos.pt").float(); op = load("obj_pose.pt").double().numpy()
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mp = load(f"{side}_mano.pt").float()
    g = int((seq / "motion_info.yaml").read_text().split(":")[1])
    T = op.shape[0]
    sd = signed_depth_fn(trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh"))
    V = {v: mano_verts(side, mp, v) for v in VARIANTS if not (v.endswith("lfix") and side == "right")}
    # human-only holding window: from first contact (official reading) +3 to grasp -3
    base = V["aa_flat"]
    dmin = np.array([np.abs(sd(to_obj(base[i], op[i]))).min() for i in range(T)])
    on = int(np.argmax(dmin < 0.02))
    win = list(range(on + 3, g - 3))
    r = {"seq": s, "side": side, "T": T, "grasp": g, "win": [win[0], win[-1]] if win else None}
    for name, verts in V.items():
        pen, tips, gap = [], [], []
        for i in win:
            d = sd(to_obj(verts[i], op[i]))
            pen.append(max(d.max(), 0) * 1000)
            tips.append(int((np.abs(d[TIPS]) < 0.010).sum()))
            gap.append(max(-d.max(), 0) * 1000)  # >0 => hand not touching at all
        r[name] = {"pen_med_mm": float(np.median(pen)), "pen_p90_mm": float(np.percentile(pen, 90)),
                   "tips_med": float(np.median(tips)), "frac_no_touch": float(np.mean(np.array(gap) > 5))}
    # robot-only window: last 15 frames (robot holds, human withdrawn)
    with torch.no_grad():
        lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
    rv = np.concatenate([v.cpu().numpy()[:, ::4] for v in lv], axis=1)
    rpen = [max(sd(to_obj(rv[i], op[i])).max(), 0) * 1000 for i in range(T - 15, T)]
    r["robot_pen_med_mm"] = float(np.median(rpen)); r["robot_pen_p90_mm"] = float(np.percentile(rpen, 90))
    rows.append(r)
    print(json.dumps(r), flush=True)
json.dump(rows, open(out, "w"), indent=1)
