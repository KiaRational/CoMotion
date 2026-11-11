"""Apply CHOIR stage 2 (GraspFlowMatching, pretrained) to DexH2R sequences.

GFM predicts, per frame, one scalar: how far to slide the whole hand along the camera ray (trans += d * ray).
Finger pose, wrist rotation and the object are unchanged. We reproduce CHOIR's test-time input preparation:
  * frame: camera at the origin, gravity-aligned (z up), x = horizontal viewing direction (their [X-fwd, Z-up])
  * camera = DexH2R Kinect 0 from the per-sequence calibration (world->kinect [R|t]; position -R^T t)
  * right-hand model; left hands mirrored by flipping x (as CHOIR does), offsets mirrored back afterwards
  * object: 4096 surface points + normals, centred and scaled to unit max radius; hand joints (manotorch order,
    mean shape) in the same normalised frame; ray = camera - MANO translation (unit)
  * ODE sampler (dopri5, atol 1e-6, rtol 1e-3), CFG scale 4.0, EMA weights - CHOIR defaults
  * applied only on frames where the human holds the object; offsets smoothed with CHOIR's (1,4,6,4,1) kernel
Output per sequence: <out>/<subj>/<obj>/<seq>/{<side>_mano.pt (translation corrected), obj_pose.pt (unchanged),
qpos.pt, motion_info.yaml, gfm_offsets.json}  -> same layout as our refinement, so compare/viewer reuse it.
usage: python run_gfm.py <motion_root> <obj_dir> <mano_np_dir> <out_root> seq ...
"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np, torch, trimesh
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
from scipy.spatial import cKDTree

GFM = Path(os.environ.get("PCGML_ROOT", "/scratch/kghasemz/PCGML")) / ("third_party/CHOIR/stage2_grasp_correction/GraspFlowMatching")
sys.path[:0] = [str(GFM), str(GFM / "manotorch")]
from model.model import GraspDepthMagSiT  # noqa: E402
from transport import Sampler, create_transport  # noqa: E402
from manotorch.manolayer import ManoLayer  # noqa: E402

root, obj_dir, mano_dir, out_root = map(Path, sys.argv[1:5])
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
CKPT = GFM / "results/050-Linear-velocity-None/checkpoints/0040000.pt"
CFG_SCALE, NPTS, KERNEL = 4.0, 4096, np.array([1.0, 4.0, 6.0, 4.0, 1.0])

model = GraspDepthMagSiT().to(dev).eval()
sd = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = sd["ema"] if "ema" in sd else sd["model"]
model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
sample_fn = Sampler(create_transport("Linear", "velocity", None, None, None)).sample_ode(
    sampling_method="dopri5", num_steps=50, atol=1e-6, rtol=1e-3, reverse=False)
mt = ManoLayer(mano_assets_root=str(mano_dir), side="right", use_pca=False, flat_hand_mean=True).to(dev)
with torch.no_grad():
    J0 = mt(torch.zeros(1, 48, device=dev)).joints[0, 0].cpu().numpy()  # mean-shape root joint at zero pose
# subject-shaped hands for phases / root joint. manotorch (center_idx=None) rotates about the root joint and the
# translation is added afterwards - the same convention as the official MANO used elsewhere in this project.
official = {s: ManoLayer(mano_assets_root=str(mano_dir), side=s, use_pca=False, flat_hand_mean=True)
            for s in ("left", "right")}
MIR = np.diag([-1.0, 1.0, 1.0])


def camera_position(seq):
    c = json.load(open(seq / "calibration" / "hand_arm_mesh_to_kinect_pcd_0.json"))["value0"]
    q, t = c["rotation"], c["translation"]
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return -R.T @ np.array([t["x"], t["y"], t["z"]])  # file maps world -> kinect


def smooth(off, valid):
    out, r = off.copy(), len(KERNEL) // 2
    for i in np.where(valid)[0]:
        num = den = 0.0
        for k, wgt in enumerate(KERNEL):
            j = i + k - r
            if 0 <= j < len(off) and valid[j]:
                num += off[j] * wgt; den += wgt
        out[i] = num / den
    return out


todo = []  # args may be subj/obj/seq or a bare subject id (expanded to all its sequences)
for a in sys.argv[5:]:
    todo += [a] if "/" in a else sorted("/".join(p.parent.parts[-3:]) for p in (root / a).glob("*/*/qpos.pt"))
for s in todo:
    seq = root / s
    if (out_root / s / "gfm_offsets.json").exists():  # resumable
        continue
    if not all((seq / f).exists() for f in ("qpos.pt", "obj_pose.pt", "motion_info.yaml", "calibration")):
        print(f"{s}: incomplete files, skipped", flush=True); continue
    subj, obj_name, idx = seq.parts[-3:]
    load = lambda f: torch.load(seq / f, map_location="cpu", weights_only=False)  # noqa: E731
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mp = load(f"{side}_mano.pt").float(); op = load("obj_pose.pt").float().numpy().astype(np.float64)
    g = int((seq / "motion_info.yaml").read_text().split(":")[1]); T = len(op)
    mesh = trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh")
    pts, fid = trimesh.sample.sample_surface(mesh, NPTS, seed=0)
    nrm = mesh.face_normals[fid]

    with torch.no_grad():  # official MANO (subject shape) for phases + the world root joint
        o = official[side](mp[:, 3:51], mp[:, 51:])
    hv = (o.verts + mp[:, None, :3]).numpy()
    root_w = (o.joints[:, 0] + mp[:, :3]).numpy().astype(np.float64)
    dmin = np.array([cKDTree(pts @ op[i, :3, :3].T + op[i, :3, 3]).query(hv[i])[0].min() for i in range(T)])
    c = dmin < 0.02
    h_on = int(np.argmax(c)) if c.any() else 0
    after = np.where(~c[g:])[0]
    rel = int(g + after[0]) if len(after) else T
    hold = np.zeros(T, bool); hold[h_on:rel] = True

    cam = camera_position(seq)
    fwd = op[:, :3, 3].mean(0) - cam; fwd[2] = 0; fwd /= np.linalg.norm(fwd)
    zf = np.array([0.0, 0.0, 1.0]); yf = np.cross(zf, fwd)
    RF = np.stack([fwd, yf, zf])  # world -> F (rows are F axes)

    fr = np.where(hold)[0]
    rootF = (root_w[fr] - cam) @ RF.T
    Rroot = RF @ axis_angle_to_matrix(mp[fr, 3:6]).numpy().astype(np.float64)
    pose = mp[fr, 6:51].numpy().reshape(-1, 15, 3).astype(np.float64)
    objF = np.einsum("ij,tjk->tik", RF, op[fr, :3, :3])
    P = np.einsum("tij,nj->tni", objF, pts) + ((op[fr, :3, 3] - cam) @ RF.T)[:, None]
    N = np.einsum("tij,nj->tni", objF, nrm)
    if side == "left":
        rootF = rootF @ MIR; Rroot = MIR @ Rroot @ MIR; pose = pose * np.array([1, -1, -1]); P = P @ MIR; N = N @ MIR
    trans = rootF - J0
    with torch.no_grad():
        jo = mt(torch.cat([matrix_to_axis_angle(torch.tensor(Rroot, dtype=torch.float32)),
                           torch.tensor(pose.reshape(-1, 45), dtype=torch.float32)], 1).to(dev)).joints.cpu().numpy()
    joints = jo + trans[:, None]
    cen = P.mean(1, keepdims=True); scale = np.linalg.norm(P - cen, axis=-1).max(1)
    ray = -trans / np.linalg.norm(trans, axis=1, keepdims=True)  # camera (origin) - hand translation

    offs = []
    for b in range(0, len(fr), 48):
        sl = slice(b, b + 48)
        pc = np.concatenate([(P[sl] - cen[sl]) / scale[sl, None, None], N[sl]], -1)
        kw = dict(cond_x=torch.tensor((joints[sl] - cen[sl]) / scale[sl, None, None], dtype=torch.float32, device=dev),
                  cond_obj_scale=torch.tensor(scale[sl, None], dtype=torch.float32, device=dev),
                  cond_camera_ray=torch.tensor(ray[sl], dtype=torch.float32, device=dev), cfg_scale=CFG_SCALE)
        with torch.no_grad():
            kw["cond_obj_pointcloud_emb"] = model.encode_condition_features(torch.tensor(pc, dtype=torch.float32, device=dev))
            z = torch.randn(len(pc), 1, 1, device=dev)
            offs.append(sample_fn(z, model.forward_inference_with_cfg, **kw)[-1].reshape(-1).cpu().numpy())
    d_norm = np.concatenate(offs) if offs else np.zeros(0)

    off = np.zeros(T); off[fr] = d_norm * scale  # metres along the (unit) ray in frame F
    off_s = smooth(off, hold)
    rayF = np.zeros((T, 3)); rayF[fr] = ray
    if side == "left":
        rayF = rayF @ MIR
    delta_w = (off_s[:, None] * rayF) @ RF  # F -> world
    new = mp.clone(); new[:, :3] += torch.tensor(delta_w, dtype=torch.float32)

    out = out_root / subj / obj_name / idx; out.mkdir(parents=True, exist_ok=True)
    torch.save(new, out / f"{side}_mano.pt"); torch.save(torch.tensor(op, dtype=torch.float32), out / "obj_pose.pt")
    for f in ("qpos.pt", "motion_info.yaml"):
        shutil.copy(seq / f, out / f)
    info = {"seq": s, "side": side, "T": T, "hold": [h_on, rel], "camera_world": cam.round(3).tolist(),
            "offset_raw_mm": (off[fr] * 1000).round(2).tolist(), "offset_smoothed_mm": (off_s[fr] * 1000).round(2).tolist()}
    json.dump(info, open(out / "gfm_offsets.json", "w"))
    a = np.abs(off_s[fr]) * 1000
    print(f"{s:36s} {side:5s} hold {h_on}-{rel} | |offset| median {np.median(a):.1f} mm, max {a.max():.1f} mm, "
          f"signed median {np.median(off_s[fr]) * 1000:+.1f} mm (+ = toward camera)", flush=True)
