"""
Convert generated clips back into DexH2R format for visualization and auditing.
We need to undo normalization and convert from 6D to axis angle form in DexH2R.
"""

import json
from pathlib import Path
import numpy as np


def rot6d_to_matrix(d):
    """[..., 6] -> [..., 3, 3]: normalise column 1, make column 2 orthogonal to it, column 3 = cross product."""
    a, b = d[..., :3], d[..., 3:]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-8)
    y = b - (x * b).sum(-1, keepdims=True) * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True).clip(1e-8)
    return np.stack([x, y, np.cross(x, y)], -1)


def matrix_to_rotvec(R):
    """[..., 3, 3] rotation matrices -> [..., 3] axis-angle vectors (direction = axis, length = angle in radians).
    Goes through a unit quaternion (Shepperd's method), which is numerically safe for every angle."""
    m = R.reshape(-1, 3, 3)
    tr = np.trace(m, axis1=1, axis2=2)
    q = np.zeros((len(m), 4))                                  # (w, x, y, z)
    c0 = tr > 0
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2
    q[c0] = np.stack([0.25 * s, (m[c0, 2, 1] - m[c0, 1, 2]) / s, (m[c0, 0, 2] - m[c0, 2, 0]) / s,
                      (m[c0, 1, 0] - m[c0, 0, 1]) / s], -1)
    for k in range(3):                                         # otherwise use the largest diagonal element
        i, j, l = k, (k + 1) % 3, (k + 2) % 3
        ck = ~c0 & (m[:, i, i] >= m[:, j, j]) & (m[:, i, i] >= m[:, l, l])
        ck &= ~q.any(1)                                        # not filled yet
        s = np.sqrt(np.maximum(1.0 + m[ck, i, i] - m[ck, j, j] - m[ck, l, l], 1e-12)) * 2
        qk = np.zeros((ck.sum(), 4))
        qk[:, 0] = (m[ck, l, j] - m[ck, j, l]) / s
        qk[:, 1 + i] = 0.25 * s
        qk[:, 1 + j] = (m[ck, j, i] + m[ck, i, j]) / s
        qk[:, 1 + l] = (m[ck, l, i] + m[ck, i, l]) / s
        q[ck] = qk
    q[q[:, 0] < 0] *= -1                                       # same rotation, angle in [0, pi]
    v = q[:, 1:]
    n = np.linalg.norm(v, axis=1)
    angle = 2 * np.arctan2(n, q[:, 0])
    rv = np.where(n[:, None] > 1e-12, v / np.maximum(n, 1e-12)[:, None] * angle[:, None], 2 * v)
    return rv.reshape(R.shape[:-2] + (3,))


def to_world(f, meta, layout):
    """De-normalised features [L, D] of one window + that clip's meta -> dict of DexH2R arrays in the world frame."""
    for key in ("R_world_to_C", "origin", "mano_J0", "betas", "side"):
        if key not in meta:
            raise KeyError(f"clip meta has no '{key}': the *_meta.json format differs from v2; tell Claude/Kiarash")
    s = lambda k: slice(*layout[k])
    RC, o = np.array(meta["R_world_to_C"], np.float64), np.array(meta["origin"], np.float64)
    to_w = lambda P: P @ RC + o
    f = f.astype(np.float64)
    L = len(f)
    mano = np.zeros((L, 61))
    mano[:, :3] = to_w(f[:, s("h_root")]) - np.array(meta["mano_J0"])          # MANO translation = root - J0
    mano[:, 3:6] = matrix_to_rotvec(RC.T @ rot6d_to_matrix(f[:, s("h_rot")]))
    mano[:, 6:51] = matrix_to_rotvec(rot6d_to_matrix(f[:, s("h_pose")].reshape(L, 15, 6))).reshape(L, 45)
    mano[:, 51:] = np.array(meta["betas"])
    q = np.zeros((L, 30))
    q[:, :3] = to_w(f[:, s("r_pos")])
    q[:, 3:6] = matrix_to_rotvec(RC.T @ rot6d_to_matrix(f[:, s("r_rot")]))
    q[:, 8:30] = f[:, s("r_joints")]
    op = np.tile(np.eye(4), (L, 1, 1))
    op[:, :3, 3] = to_w(f[:, s("o_pos")])
    op[:, :3, :3] = RC.T @ rot6d_to_matrix(f[:, s("o_rot")])
    return {f"{meta['side']}_mano.pt": mano, "qpos.pt": q, "obj_pose.pt": op}


def sample_dir(out, task, meta, direction, k):
    """<out>/<task>/<subject>/<object>/<clip>_<h2r|r2h>_<k>: the subj/obj/idx layout the viewer and audit expect."""
    parts = str(meta["seq"]).split("/")
    subj, obj, idx = (["x"] * 3 + parts)[-3:]
    return Path(out) / task / subj / obj / f"{idx}_{'r2h' if direction else 'h2r'}_{k}"


def write_sample(d, tracks, grasp, info):
    """Save one sample folder (torch is imported here only, so the rest of this file needs only numpy)."""
    import torch
    d.mkdir(parents=True, exist_ok=True)
    for name, arr in tracks.items():
        torch.save(torch.tensor(arr, dtype=torch.float32), d / name)
    (d / "motion_info.yaml").write_text(f"grasp_begin_frame_index: {int(grasp)}\n")
    json.dump(info, open(d / "sample_info.json", "w"), indent=1)