"""Inspect GeneOH TACO example input pkl and reconstruction output (shapes, units, frames)."""
import os, pickle, sys
import numpy as np
R = os.environ.get("PCGML_ROOT", "/scratch/kghasemz/PCGML") + "/third_party/GeneOH-Diffusion/data/taco/"
d = pickle.load(open(R + "source_data/20231104_017.pkl", "rb"))
print("== input pkl")
for k, v in d.items():
    a = np.asarray(v)
    print(f"{k:14s} {type(v).__name__:10s} {a.shape} {a.dtype} range [{a.min():.3f}, {a.max():.3f}]" if a.dtype != object else f"{k} {type(v)}")
o = np.load(R + "result/optimized_infos_sv_dict_seed_0_tag_20231104_017_jts_spatial_t_100__st_0_ntag_4.npy", allow_pickle=True).item()
print("== output")
for k, v in o.items():
    a = np.asarray(v)
    print(f"{k:28s} {a.shape} {a.dtype}" + (f" range [{a.min():.3f}, {a.max():.3f}]" if a.dtype.kind == 'f' else ""))
hv_in = np.asarray(d["hand_verts"]); hv_out = np.asarray(o["hand_verts"])
n = min(len(hv_in), len(hv_out))
print("input T", len(hv_in), "output T", len(hv_out))
print("mean |out - in| per frame (mm), first 5 / last:", (np.linalg.norm(hv_out[:n] - hv_in[:n], axis=-1).mean(1) * 1000)[[0, 1, 2, 3, 4, n - 1]].round(1))
print("centroid in[0]", hv_in[0].mean(0).round(3), "out[0]", hv_out[0].mean(0).round(3))
ov = np.asarray(d["obj_verts"]); P = np.asarray(d["obj_pose"])
print("obj_verts[0] centroid", ov[0].mean(0).round(3), "obj_pose[0] t", P[0, :3, 3].round(3))
