"""Dataset-wide statistics over DexH2R_motion to settle preprocessing choices. CPU only.
usage: python stats_all.py <motion_root> <obj_model_dir> <mano_np_dir> <out_json>"""
import json, sys
from pathlib import Path
import numpy as np, torch, trimesh, mano
from scipy.spatial import cKDTree

root, obj_dir, mano_dir, out = map(Path, sys.argv[1:5])
torch.set_num_threads(4)
load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
models = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                       flat_hand_mean=True) for s in ("left", "right")}
pts = {}
rows = []
seqs = sorted(p.parent for p in root.glob("*/*/*/qpos.pt"))
print("sequences:", len(seqs), flush=True)
for k, seq in enumerate(seqs):
    subj, obj, idx = seq.parts[-3:]
    r = {"seq": f"{subj}/{obj}/{idx}"}
    try:
        q = load(seq / "qpos.pt").float(); op = load(seq / "obj_pose.pt").float()
        side = "left" if (seq / "left_mano.pt").exists() else "right"
        mp = load(seq / f"{side}_mano.pt").float()
        g = int((seq / "motion_info.yaml").read_text().split(":")[1])
        T = op.shape[0]
        r.update(T=T, Tq=q.shape[0], Tm=mp.shape[0], qd=q.shape[1], md=mp.shape[1], side=side, grasp=g,
                 nan=bool(torch.isnan(q).any() or torch.isnan(mp).any() or torch.isnan(op).any()),
                 q67_absmax=float(q[:, 6:8].abs().max()),
                 betas_std=float(mp[:, 51:].std(0).max()),
                 frozen_mano=int((mp[1:] - mp[:-1]).abs().max(1).values.eq(0).sum()),
                 det_err=float((torch.linalg.det(op[:, :3, :3]) - 1).abs().max()))
        mm = models[side]
        with torch.no_grad():
            o = mm(betas=mp[:, 51:], global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
        hv = o.vertices.numpy()
        if obj not in pts:
            pts[obj] = np.asarray(trimesh.load(obj_dir / f"{obj}.obj", force="mesh").sample(3000), np.float32)
        opn = op.numpy(); n = min(T, len(hv))
        dh = np.array([cKDTree(pts[obj] @ opn[i, :3, :3].T + opn[i, :3, 3]).query(hv[i])[0].min() for i in range(n)])
        c = dh < 0.02
        h_on = int(np.argmax(c)) if c.any() else -1
        after = np.where(~c[g:])[0]
        rel = int(g + after[0]) if len(after) else -1
        # gaps in human contact before the robot grasps (object would be unsupported)
        gap = int((~c[h_on:g]).sum()) if h_on >= 0 else -1
        wrist = o.joints[:, 0].numpy()
        v = np.linalg.norm(np.diff(wrist, axis=0), axis=1) * 15  # m/s at 15 fps
        ov = np.linalg.norm(np.diff(opn[:, :3, 3], axis=0), axis=1) * 15
        pv = np.linalg.norm(np.diff(q[:, :3].numpy(), axis=0), axis=1) * 15
        r.update(h_on=h_on, release=rel, gap_pre_grasp=gap, d_start=float(dh[0]), d_end=float(dh[-1]),
                 wrist_vmax=float(v.max()), wrist_v_reach=float(v[:max(h_on, 1)].max()) if h_on > 0 else 0.0,
                 wrist_v_withdraw=float(v[rel:].max()) if 0 <= rel < len(v) else 0.0,
                 obj_vmax=float(ov.max()), palm_vmax=float(pv.max()),
                 wrist_start=wrist[0].round(3).tolist(), wrist_end=wrist[-1].round(3).tolist(),
                 obj_start=opn[0, :3, 3].round(3).tolist(), palm_start=q[0, :3].numpy().round(3).tolist())
    except Exception as e:
        r["error"] = repr(e)
    rows.append(r)
    if k % 200 == 0:
        print(k, json.dumps(r), flush=True)
json.dump(rows, open(out, "w"))
print("saved", out)
