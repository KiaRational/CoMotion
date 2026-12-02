"""Are the generated human-hand features self-consistent?

The model outputs the hand twice: as MANO parameters (root, global orient, 15 finger rotations) and as 21 joint
positions (+ 21 joint->object vectors). The audit / viewer rebuild the mesh from the PARAMETERS. If the two disagree,
penetration measured from the parameters can be large even when the generated joints are fine.
Per sample: |joints(MANO(params)) - generated joints| and the penetration of each version (joint-level, signed distance).
usage: python check_consistency.py <data_dir> <split> <mano_dir> <obj_dir> <samples_root> [modes...]
"""
import json, sys
from pathlib import Path
import numpy as np, torch, trimesh, open3d as o3d
import mano

data, split, mano_dir, obj_dir, root = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
modes = sys.argv[6:] or ["gt", "joint", "robot", "human"]
TIPS = [745, 317, 444, 556, 673]  # MANO fingertip vertices (thumb, index, middle, ring, little)
meta = {m["seq"]: m for m in json.load(open(Path(data) / f"{split}_meta.json"))}
models = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                       flat_hand_mean=True) for s in ("left", "right")}
scenes = {}


def scene(o):
    if o not in scenes:
        m = trimesh.load(obj_dir / f"{o}.obj", force="mesh"); rc = o3d.t.geometry.RaycastingScene()
        rc.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
        scenes[o] = rc
    return scenes[o]


def pen_mm(rc, P, op):  # P [T,N,3] world -> per-frame max penetration depth (mm, >= 0)
    loc = np.einsum("tji,tnj->tni", op[:, :3, :3], P - op[:, None, :3, 3])
    d = rc.compute_signed_distance(o3d.core.Tensor(loc.reshape(-1, 3).astype(np.float32)), nsamples=3).numpy()
    return np.clip(-d.reshape(P.shape[:2]).min(1), 0, None) * 1000


for mode in modes:
    rows = []
    for d in sorted((root / mode).glob("*/*/*")):
        f = np.load(d / "features.npy").astype(np.float64); info = json.load(open(d / "sample_info.json"))
        m = meta[info["seq"]]; side = m["side"]; T = len(f)
        RC, o = np.array(m["R_world_to_C"]), np.array(m["origin"])
        mp = torch.load(d / f"{side}_mano.pt", weights_only=False).float()
        op = torch.load(d / "obj_pose.pt", weights_only=False).double().numpy()
        with torch.no_grad():
            mo = models[side](betas=mp[:, 51:], global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
        Jp = np.concatenate([mo.joints.numpy(), mo.vertices.numpy()[:, TIPS]], 1).astype(np.float64)  # from params (world)
        Jg = f[:, 99:162].reshape(T, 21, 3) @ RC + o                                                    # generated (world)
        err = np.linalg.norm(Jp - Jg, axis=-1) * 1000                                                    # [T,21] mm
        rc = scene(m["obj"])
        rows.append([err.mean(), err[:, 0].mean(), err[:, 16:].mean(),
                     np.percentile(pen_mm(rc, Jp, op), 90), np.percentile(pen_mm(rc, Jg, op), 90),
                     np.linalg.norm(Jg[:, 0] - (f[:, 0:3] @ RC + o), axis=-1).mean() * 1000])
    r = np.array(rows)
    print(f"{root.parent.name}/{mode:6s} n={len(r):3d} | params-vs-generated joints: all {np.median(r[:, 0]):6.1f} mm, "
          f"wrist {np.median(r[:, 1]):6.1f}, tips {np.median(r[:, 2]):6.1f} | joint penetration p90: from params "
          f"{np.median(r[:, 3]):5.1f} mm, generated joints {np.median(r[:, 4]):5.1f} mm | h_root vs joint0 {np.median(r[:, 5]):5.1f} mm",
          flush=True)
