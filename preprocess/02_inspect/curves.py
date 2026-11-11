"""Print per-frame human-object distance, wrist & object positions for given sequences."""
import sys
from pathlib import Path
import numpy as np, torch, trimesh, mano
from scipy.spatial import cKDTree
root, obj_dir, mano_dir = map(Path, sys.argv[1:4])
load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
for s in sys.argv[4:]:
    seq = root / s; obj = seq.parent.name
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mp = load(seq / f"{side}_mano.pt").float(); op = load(seq / "obj_pose.pt").float().numpy(); q = load(seq/"qpos.pt").float().numpy()
    mm = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=1, flat_hand_mean=True)
    ov = np.asarray(trimesh.load(obj_dir / f"{obj}.obj", force="mesh").sample(2000))
    g = int((seq / "motion_info.yaml").read_text().split(":")[1])
    print(f"=== {s} side={side} grasp={g} T={len(op)}  betas[0:3]={mp[0,51:54].numpy().round(2)}")
    print(" f   dH(cm) wrist_xyz            obj_xyz              palm_xyz             mano_transl_std_over_seq")
    for i in list(range(0, len(op), 10)) + [len(op)-1]:
        with torch.no_grad():
            p = mp[i:i+1]; o = mm(betas=p[:, 51:], global_orient=p[:, 3:6], hand_pose=p[:, 6:51], transl=p[:, :3])
        hv = o.vertices[0].numpy(); w = o.joints[0, 0].numpy()
        d = cKDTree(ov @ op[i, :3, :3].T + op[i, :3, 3]).query(hv)[0].min()
        print(f"{i:3d} {d*100:6.1f}  {np.round(w,3)}  {np.round(op[i,:3,3],3)}  {np.round(q[i,:3],3)}")
    print("is mano constant over frames? max |diff|:", float((mp - mp[0]).abs().max()))
