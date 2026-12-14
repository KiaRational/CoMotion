"""DexH2R / CoMotion hand-over windows -> v2d result bundles (input of the v2d FlashCHORD SAC pipeline).

Only the HUMAN part of a human->robot hand-over is exported: the human MANO hand (right or left, as recorded) picks the object up and carries it
until the robot also holds it (first both-holding frame + PAD frames). The robot hand of the hand-over is dropped:
the Sharpa hand in v2d tracks the human hand + object. The other hand is marked not observed (is_valid False),
parked 0.8 m above the start, so the v2d hand mask ignores it.

Bundle (fields as v2d export_result_bundle.py, single-object form, camera = world, identity):
  <v2d>/robot/clips/<seq>/outputs/result/{result.npz, manifest.json, mesh.obj, mesh_0.obj}
MANO: DexH2R stores right_mano.pt [T,61] = transl 3 | global_orient 3 | hand_pose 45 (PCA space, 45 comps,
flat_hand_mean) | betas 10, root at J0(betas) + transl -- the v2d loader uses the same root convention
(center_idx None, flat_hand_mean True) with axis-angle finger pose, so the PCA pose is expanded (checked numerically).
usage (cwd = DexH2R/GraspAndMotionet, dexviz venv):
  python to_v2d.py <v2d_root> <object_model_dir> <mano_np_dir> <seq>=<sample dir>:<object> ...
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, torch
from scipy.spatial.transform import Rotation

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
import mano  # noqa: E402

v2d, obj_dir, mano_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FPS, PAD = 15.0, 4
# DexH2R layers (num_pca_comps=45 switches PCA off in this mano package: hand_pose is axis-angle already)
DX = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                   flat_hand_mean=True) for s in ("right", "left")}
AA = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), use_pca=False, batch_size=1,
                   flat_hand_mean=True) for s in ("right", "left")}
print("DexH2R layer use_pca:", {s: m.use_pca for s, m in DX.items()}, flush=True)


def se3(R, t):
    T = np.tile(np.eye(4), (len(R), 1, 1)); T[:, :3, :3] = R; T[:, :3, 3] = t
    return T


report = []
for arg in sys.argv[4:]:
    seq, rest = arg.split("=", 1); sd, obj = rest.rsplit(":", 1); sd = Path(sd)
    side = "right" if (sd / "right_mano.pt").exists() else "left"
    other = "left" if side == "right" else "right"
    mp = torch.load(sd / f"{side}_mano.pt", weights_only=False).float()
    op = torch.load(sd / "obj_pose.pt", weights_only=False).float().numpy().astype(np.float64)
    flags = np.load(sd / "features.npy")[:, 301:303] > 0.5
    both = np.nonzero(flags[:, 0] & flags[:, 1])[0]
    held = np.nonzero(flags[:, 0])[0]
    n = min(len(mp), int(both[0]) + PAD + 1) if len(both) else len(mp)
    n = max(n, 30)
    mp, op = mp[:n], op[:n]
    transl, orient, hp, betas = mp[:, :3], mp[:, 3:6], mp[:, 6:51], mp[:, 51:61]
    finger = hp @ torch.as_tensor(DX[side].hand_components).float() if DX[side].use_pca else hp
    with torch.no_grad():  # same mesh from the DexH2R layer and the plain axis-angle layer
        v1 = DX[side](betas=betas, global_orient=orient, hand_pose=hp, transl=transl).vertices
        o2 = AA[side](betas=betas, global_orient=orient, hand_pose=finger, transl=transl)
    err = float((v1 - o2.vertices).norm(dim=-1).max()) * 1000
    beta = betas[0].numpy().astype(np.float32)
    o_np, t_np, f_np = orient.numpy().astype(np.float64), transl.numpy().astype(np.float64), finger.numpy().astype(np.float32)
    wrist = o2.joints[:, 0].numpy().astype(np.float64)
    Rw = Rotation.from_rotvec(o_np).as_matrix()
    if side == "left":
        # the v2d loader expects left hands in right-hand parameter space (WiLoR/HaMeR) and negates the y,z
        # axis-angle components itself; pre-negate so it recovers DexH2R's native-left parameters
        o_np = o_np * np.array([1.0, -1.0, -1.0])
        f_np = (f_np.reshape(n, 15, 3) * np.array([1.0, -1.0, -1.0], np.float32)).reshape(n, 45)
    park = op[0, :3, 3] + np.array([0.0, 0.0, 0.8])            # unobserved other hand, far above the scene
    zl, I3 = np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))
    H = {f"hand_{side}_betas": beta, f"hand_{side}_wrist_orient_in_camera": o_np, f"hand_{side}_wrist_trans_in_camera": t_np,
         f"hand_{side}_wrist_to_camera_transform": se3(Rw, wrist), f"hand_{side}_wrist_to_world_transform": se3(Rw, wrist),
         f"hand_{side}_finger_pose": f_np, f"hand_{side}_scale": np.float64(1.0),
         f"hand_{side}_is_valid": np.ones(n, bool), f"hand_{side}_is_interpolated": np.zeros(n, bool),
         f"hand_{other}_betas": beta, f"hand_{other}_wrist_orient_in_camera": zl, f"hand_{other}_wrist_trans_in_camera": zl + park,
         f"hand_{other}_wrist_to_camera_transform": se3(I3, zl + park), f"hand_{other}_wrist_to_world_transform": se3(I3, zl + park),
         f"hand_{other}_finger_pose": np.zeros((n, 45), np.float32), f"hand_{other}_scale": np.float64(1.0),
         f"hand_{other}_is_valid": np.zeros(n, bool), f"hand_{other}_is_interpolated": np.zeros(n, bool)}
    out = v2d / "robot" / "clips" / seq / "outputs" / "result"
    out.mkdir(parents=True, exist_ok=True)
    I = np.tile(np.eye(4), (n, 1, 1)); ts = np.arange(n) / FPS
    np.savez(out / "result.npz", fps=np.float64(FPS), timestamps=ts, camera_to_world_transform=I,
             camera_is_valid=np.ones(n, bool), camera_intrinsics=np.array([600.0, 600.0, 320.0, 240.0]),
             object_to_camera_transform=op, object_to_world_transform=op, object_scale=np.float64(1.0),
             object_is_valid=np.ones(n, bool), **H)
    for m in ("mesh.obj", "mesh_0.obj"):
        shutil.copy(obj_dir / f"{obj}.obj", out / m)
    seg = {"frames": [0, n], "side": side, "first_both_hold": int(both[0]) if len(both) else None,
           "first_human_hold": int(held[0]) if len(held) else None, "pad": PAD}
    man = {"schema_version": 2, "n_frames": n, "fps": FPS, "timestamps": ts.tolist(),
           "sources": {"run": f"dexh2r_{seq}", "object": obj, "sample_dir": str(sd)},
           "loader_ground_z_offset": 0.0, "camera_pose_convention": "identity (DexH2R world, z up)", "segment": seg}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    r = dict(seq=seq, obj=obj, **seg, layer_check_mm=round(err, 4), obj_z0=round(float(op[0, 2, 3]), 3),
             obj_lift_cm=round(float((op[:, 2, 3].max() - op[0, 2, 3]) * 100), 1))
    report.append(r); print(r, flush=True)
json.dump(report, open(v2d / "robot" / "clips" / "dexh2r_export.json", "w"), indent=1)
