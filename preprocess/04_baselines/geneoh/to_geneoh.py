"""Convert DexH2R sequences to GeneOH-Diffusion's TACO-style input (.pkl + .obj per sequence).

Left hands  -> TACO "use_left" keys: hand_pose [T,48] (orient+45 axis-angle, flat mean), hand_trans, hand_shape
Right hands -> native keys: rot_r [T,3], pose_r [T,45] (relative to MANO hands_mean, since GeneOH's right
               layer uses flat_hand_mean=False), trans_r [T,3], shape_r [1,10]
Both        -> hand_verts [T,778,3] (official MANO, our reading), hand_faces, obj_verts [T,N,3] (posed mesh),
               obj_faces, obj_pose [T,4,4]; all in metres, DexH2R world frame.
Run in the dexviz env (has `mano`).
usage: python to_geneoh.py <motion_root> <obj_dir> <mano_np_dir> <out_dir> subj/obj/seq ...
"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch, trimesh, mano

import os  # noqa: E402
root, obj_dir, mano_dir, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
OBJ_POSE_ROOT = Path(os.environ["OBJ_POSE_ROOT"]) if os.environ.get("OBJ_POSE_ROOT") else None
TAG_SUFFIX = os.environ.get("TAG_SUFFIX", "")
raw = {s: pickle.load(open(mano_dir / f"MANO_{s.upper()}.pkl", "rb")) for s in ("left", "right")}
manifest = []
for s in sys.argv[5:]:
    seq = root / s
    subj, obj_name, idx = seq.parts[-3:]
    tag = f"{subj}_{obj_name}_{idx}" + TAG_SUFFIX
    load = lambda f: torch.load(seq / f, map_location="cpu", weights_only=False)  # noqa: E731
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mp = load(f"{side}_mano.pt").float()
    op = load("obj_pose.pt").float().numpy()
    if OBJ_POSE_ROOT:  # hybrid: raw human hand + object pose corrected by our optimiser
        op = torch.load(OBJ_POSE_ROOT / subj / obj_name / idx / "obj_pose.pt", map_location="cpu",
                        weights_only=False).float().numpy()
    T = mp.shape[0]
    betas = mp[:, 51:].mean(0)
    mm = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T,
                   flat_hand_mean=True)
    with torch.no_grad():
        o = mm(betas=betas[None].expand(T, -1), global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3])
    hv = o.vertices.numpy().astype(np.float32)
    mesh = trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh")
    ov = np.asarray(mesh.vertices, np.float32); of = np.asarray(mesh.faces, np.int32)
    obj_verts = (np.einsum("tij,nj->tni", op[:, :3, :3], ov) + op[:, None, :3, 3]).astype(np.float32)
    d = {"hand_verts": hv, "hand_faces": np.asarray(mm.faces, np.int64), "obj_verts": obj_verts, "obj_faces": of,
         "obj_pose": op.astype(np.float32)}
    if side == "left":
        d.update(hand_pose=mp[:, 3:51].numpy().astype(np.float32), hand_trans=mp[:, :3].numpy().astype(np.float32),
                 hand_shape=betas.numpy().astype(np.float32))
    else:
        hands_mean = np.asarray(raw["right"]["hands_mean"], np.float32)
        d.update(rot_r=mp[:, 3:6].numpy().astype(np.float32),
                 pose_r=(mp[:, 6:51].numpy() - hands_mean).astype(np.float32),
                 trans_r=mp[:, :3].numpy().astype(np.float32), shape_r=betas.numpy()[None].astype(np.float32))
    pickle.dump(d, open(out / f"{tag}.pkl", "wb"))
    mesh.export(out / f"{tag}.obj")
    manifest.append({"seq": s, "tag": tag, "side": side, "T": T, "obj_nverts": len(ov)})
    print(json.dumps(manifest[-1]), flush=True)
mf = out / "manifest.json"  # merge with any existing entries (plain and hybrid runs share one manifest)
old = [m for m in (json.load(open(mf)) if mf.exists() else []) if m["tag"] not in {x["tag"] for x in manifest}]
json.dump(old + manifest, open(mf, "w"), indent=1)
