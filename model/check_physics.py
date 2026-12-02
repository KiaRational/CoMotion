"""Sanity check of physics.py on GROUND TRUTH: derived joints / keypoints must match the preprocessed ones (geo ~ 0),
SDF-grid distances must match the stored distance features, gap / penetration must be at data level (~1-2 mm).
usage: python check_physics.py <data_dir> [split] [n_batches]"""
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "preprocess" / "07_build_dataset")]
from dataset import HandoverDataset  # noqa: E402
from features import Layout  # noqa: E402
import physics  # noqa: E402

data = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "val"; nb = int(sys.argv[3]) if len(sys.argv) > 3 else 3
dev = "cuda" if torch.cuda.is_available() else "cpu"
full = Layout(data); lay = physics.ParamLayout(full.L)
kin = physics.Kinematics("/scratch/kghasemz/PCGML/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np",
                         "/scratch/kghasemz/PCGML/DexH2R/GraspAndMotionet", dev); kin.lay = lay
sdf = physics.SDFBank(Path(data) / "sdf_grids.npz", dev)
ds = HandoverDataset(data, split, L=160, reverse="both", train=False)
mean, std = torch.tensor(ds.mean, device=dev), torch.tensor(ds.std, device=dev)
cols = torch.tensor(lay.cols, device=dev)
for i, b in enumerate(DataLoader(ds, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))):
    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    xf = b["x"] * std + mean
    with torch.no_grad():
        L, aux = physics.physics_losses(kin, sdf, xf[..., cols], xf, b, b["mask"], torch.ones(len(xf), device=dev))
        Jg = xf[..., slice(*full.L["h_joints"])].reshape(*xf.shape[:2], 21, 3)
        Kg = xf[..., slice(*full.L["r_kp"])].reshape(*xf.shape[:2], 6, 3)
        m = b["mask"] > 0
        ej = ((aux["J"] - Jg).norm(dim=-1)[m] * 1000); ek = ((aux["RK"] - Kg).norm(dim=-1)[m] * 1000)
    print(f"batch {i}: joints err mean {ej.mean():.3f} max {ej.max():.3f} mm | robot kp err mean {ek.mean():.3f} max {ek.max():.3f} mm | "
          + " ".join(f"{k} {float(v):.3f}" for k, v in L.items()), flush=True)
    if i + 1 == nb:
        break
