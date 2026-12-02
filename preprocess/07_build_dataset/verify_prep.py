"""Round-trip check: decode preprocess.py features back to the world and compare with the refined source files.
usage (cwd DexH2R/GraspAndMotionet): python verify_prep.py <data_dir> <refined_root> <mano_np_dir> [n]"""
import json, os, sys
from pathlib import Path
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot

_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{"map_location": "cpu", **k})
import mano  # noqa: E402

data, root, mano_dir = map(Path, sys.argv[1:4]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
z = np.load(data / "train.npz"); meta = json.load(open(data / "train_meta.json"))


def from6d(d):
    a, b = d[..., :3], d[..., 3:]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    y = b - (x * b).sum(-1, keepdims=True) * x; y /= np.linalg.norm(y, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


errs = []
for i in np.linspace(0, len(meta) - 1, n).astype(int):
    m = meta[i]; f = z["feats"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float64); T = len(f)
    RC, o = np.array(m["R_world_to_C"]), np.array(m["origin"])
    toW = lambda P: P @ RC + o  # noqa: E731
    seq = (Path(os.environ["ROLE_SWAP"]) if m.get("direction") else root) / m["seq"]; side = m["side"]  # R->H clips: stage-8 output
    mp = torch.load(seq / f"{side}_mano.pt", weights_only=False).float(); q = torch.load(seq / "qpos.pt", weights_only=False).float()
    op = torch.load(seq / "obj_pose.pt", weights_only=False).float().numpy()
    Rg = RC.T @ from6d(f[:, 3:9]); pose = Rot.from_matrix(from6d(f[:, 9:99].reshape(T, 15, 6)).reshape(-1, 3, 3)).as_rotvec().reshape(T, 45)
    transl = toW(f[:, 0:3]) - np.array(m["mano_J0"])
    mm = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T, flat_hand_mean=True)
    b = torch.tensor(m["betas"], dtype=torch.float32)[None].expand(T, -1)
    with torch.no_grad():
        v1 = mm(betas=b, global_orient=torch.tensor(Rot.from_matrix(Rg).as_rotvec(), dtype=torch.float32),
                hand_pose=torch.tensor(pose, dtype=torch.float32), transl=torch.tensor(transl, dtype=torch.float32)).vertices.numpy()
        v0 = mm(betas=b, global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3]).vertices.numpy()
    e_h = np.abs(v1 - v0).max() * 1000
    e_r = max(np.abs(toW(f[:, 162:165]) - q[:, :3].numpy()).max(), np.abs(RC.T @ from6d(f[:, 165:171]) - Rot.from_rotvec(q[:, 3:6].numpy()).as_matrix()).max()) * 1000
    e_o = np.abs(toW(f[:, 193:196]) - op[:, :3, 3]).max() * 1000
    e_or = np.abs(RC.T @ from6d(f[:, 196:202]) - op[:, :3, :3]).max()
    e_j = np.abs(toW(f[:, 99:162].reshape(T, 21, 3))[:, 0] - toW(f[:, 0:3])).max() * 1000
    errs.append((e_h, e_r, e_o, e_or, e_j))
    print(f"{m['seq']:36s} hand verts {e_h:.3f} mm | robot pos/rot {e_r:.3f} | object pos {e_o:.3f} mm rot {e_or:.1e} | root==joint0 {e_j:.3f} mm "
          f"| contact frac h {f[:, -2].mean():.2f} r {f[:, -1].mean():.2f}")
e = np.array(errs).max(0)
print("MAX errors:", e.round(4), "-> PASS" if e[0] < 1 and e[2] < 1 and e[1] < 1 else "-> FAIL")
