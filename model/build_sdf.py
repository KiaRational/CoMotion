"""Per-object signed-distance grids for the physics losses (object frame, same object order as <data>/objects.npz).
usage: python build_sdf.py <data_dir> <obj_model_dir> [G=96] [pad_m=0.04]   ->  <data_dir>/sdf_grids.npz (vol [N,G,G,G], lo, hi)
vol is stored z-major ([z,y,x]) so torch grid_sample with (x,y,z) coordinates reads it directly."""
import sys
from pathlib import Path
import numpy as np, open3d as o3d, trimesh

data, obj_dir = Path(sys.argv[1]), Path(sys.argv[2])
G = int(sys.argv[3]) if len(sys.argv) > 3 else 96
pad = float(sys.argv[4]) if len(sys.argv) > 4 else 0.04
names = list(np.load(data / "objects.npz")["names"])
vols, los, his = [], [], []
for n in names:
    m = trimesh.load(obj_dir / f"{n}.obj", force="mesh")
    lo, hi = m.bounds[0] - pad, m.bounds[1] + pad
    ax = [np.linspace(lo[i], hi[i], G) for i in range(3)]
    zz, yy, xx = np.meshgrid(ax[2], ax[1], ax[0], indexing="ij")
    P = np.stack([xx, yy, zz], -1).reshape(-1, 3).astype(np.float32)
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    d = rc.compute_signed_distance(o3d.core.Tensor(P), nsamples=3).numpy().reshape(G, G, G)
    vols.append(d.astype(np.float32)); los.append(lo); his.append(hi)
    print(f"{n:32s} box {np.round(hi - lo, 3)} m  voxel {np.max(hi - lo) / (G - 1) * 1000:.1f} mm  inside {np.mean(d < 0) * 100:.1f}%", flush=True)
np.savez_compressed(data / "sdf_grids.npz", vol=np.stack(vols), lo=np.array(los, np.float32), hi=np.array(his, np.float32),
                    names=np.array(names))
print("wrote", data / "sdf_grids.npz")
