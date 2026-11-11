"""Survey DexH2R sequences: shapes, timing (grasp / human release), object motion. CPU only.
usage: python survey.py <subject_dir> <obj_model_dir> <mano_np_dir> <out_json>"""
import json, sys
from pathlib import Path
import numpy as np, torch, trimesh
from scipy.spatial import cKDTree
import mano

subj, obj_dir, mano_dir, out = map(Path, sys.argv[1:5])
load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
models, meshes, rows = {}, {}, []
first = True
for seq in sorted(p.parent for p in subj.glob("*/*/qpos.pt")):
    obj = seq.parent.name
    r = {"seq": f"{subj.name}/{obj}/{seq.name}"}
    q = load(seq / "qpos.pt").float(); op = load(seq / "obj_pose.pt").float()
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mp = load(seq / f"{side}_mano.pt").float()
    fa = load(seq / "forearm_pos.pt") if (seq / "forearm_pos.pt").exists() else None
    g = int((seq / "motion_info.yaml").read_text().split(":")[1])
    T = op.shape[0]
    r.update(T=T, q_shape=list(q.shape), mano_shape=list(mp.shape), obj_shape=list(op.shape), side=side, grasp=g,
             fa_shape=list(fa.shape) if torch.is_tensor(fa) else str(type(fa)),
             nan=bool(torch.isnan(q).any() or torch.isnan(mp).any() or torch.isnan(op).any()),
             n_zcam=len(list((seq / "zcam").iterdir())) if (seq / "zcam").exists() else -1)
    if first:
        print("qpos[0]", q[0].numpy().round(3)); print("qpos[-1]", q[-1].numpy().round(3))
        print("mano[0][:6]", mp[0, :6].numpy().round(3)); print("obj_pose[0]\n", op[0].numpy().round(3))
        if torch.is_tensor(fa): print("forearm[0]", fa[0].numpy().round(3) if fa.ndim > 1 else fa.numpy().round(3))
        first = False
    if side not in models:
        models[side] = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45,
                                 batch_size=1, flat_hand_mean=True)
    mm = models[side]
    with torch.no_grad():
        o = mm(betas=mp[:, 51:], global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3],
               batch_size=mp.shape[0]) if False else None
        verts = []
        for i in range(mp.shape[0]):
            p = mp[i:i+1]
            verts.append(mm(betas=p[:, 51:], global_orient=p[:, 3:6], hand_pose=p[:, 6:51], transl=p[:, :3]).vertices[0].numpy())
    hv = np.stack(verts)
    if obj not in meshes:
        m = trimesh.load(obj_dir / f"{obj}.obj", force="mesh"); meshes[obj] = np.asarray(m.sample(2000), np.float32)
    ov = meshes[obj]; opn = op.numpy()
    dh = np.array([cKDTree(ov @ opn[i, :3, :3].T + opn[i, :3, 3]).query(hv[i])[0].min() for i in range(min(T, len(hv)))])
    oc = opn[:, :3, 3]; ospeed = np.linalg.norm(np.diff(oc, axis=0), axis=1)
    palm = q[:, :3].numpy(); dpalm = np.linalg.norm(palm - oc, axis=1)
    after = np.where(dh[g:] > 0.02)[0]
    r.update(release=int(g + after[0]) if len(after) else -1,
             d_human_start=float(dh[0]), d_human_grasp=float(dh[min(g, len(dh)-1)]), d_human_end=float(dh[-1]),
             d_human_min=float(dh.min()), d_palm_obj_start=float(dpalm[0]), d_palm_obj_end=float(dpalm[-1]),
             obj_travel=float(np.linalg.norm(oc[-1] - oc[0])), obj_speed_max=float(ospeed.max()),
             obj_speed_pre=float(ospeed[:g].mean()) if g > 1 else 0.0,
             obj_speed_post=float(ospeed[g:].mean()) if g < T - 1 else 0.0,
             robot_speed_end=float(np.linalg.norm(palm[-1] - palm[-2])),
             wrist_travel=float(np.linalg.norm(mp[-1, :3] - mp[0, :3])))
    rows.append(r); print(json.dumps(r))
json.dump(rows, open(out, "w"), indent=1)
