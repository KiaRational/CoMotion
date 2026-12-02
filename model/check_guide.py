"""Calibration: the phase-aware guidance cost on RECORDED clips (with their recorded contact flags) should be ~0;
any term that is large on real data would push samples away from real behaviour.
usage: python check_guide.py --data <data_dir> [--split val] [--n 64]"""
import argparse, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "preprocess" / "07_build_dataset")]
from dataset import HandoverDataset  # noqa: E402
import physics  # noqa: E402
from features import Layout  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--split", default="val")
p.add_argument("--n", type=int, default=64); a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
full = Layout(a.data); lay = physics.ParamLayout(full.L)
kin = physics.Kinematics("/scratch/kghasemz/PCGML/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np",
                         "/scratch/kghasemz/PCGML/DexH2R/GraspAndMotionet", dev); kin.lay = lay
sdf = physics.SDFBank(Path(a.data) / "sdf_grids.npz", dev)
ds = HandoverDataset(a.data, a.split, L=160, reverse="both", train=False)
cols = torch.tensor(lay.cols, device=dev)
tot = {}
for b0 in range(0, min(a.n, len(ds)), 16):
    batch = [ds[j] for j in range(b0, min(b0 + 16, a.n, len(ds)))]
    B = {k: (torch.stack([x[k] for x in batch]).to(dev) if torch.is_tensor(batch[0][k]) else [x[k] for x in batch]) for k in batch[0]}
    P = ds.denormalise(B["x"])[..., cols]
    with torch.no_grad():
        _, info = physics.phase_cost(kin, sdf, P, B, B["mask"])
    for k, v in info.items():
        tot.setdefault(k, []).append(v)
    c = P[..., lay.s("contact")]
    print(f"batch {b0}: flags h {float((c[...,0]>0.5).float().mean()):.2f} r {float((c[...,1]>0.5).float().mean()):.2f}", {k: round(v, 2) for k, v in info.items()}, flush=True)
print("recorded clips, mean per term (mm^2):", {k: round(sum(v) / len(v), 3) for k, v in tot.items()})
print("grip regions sizes:", [len(x) for x in physics.grip_regions(kin)])

# ---- diagnostics: distributions behind each term on recorded clips
import numpy as np
batch = [ds[j] for j in range(0, min(32, len(ds)))]
B = {k: (torch.stack([x[k] for x in batch]).to(dev) if torch.is_tensor(batch[0][k]) else [x[k] for x in batch]) for k in batch[0]}
P = ds.denormalise(B["x"])[..., cols]; m = B["mask"] > 0
with torch.no_grad():
    Bn, L = P.shape[:2]; oid = B["obj_id"]
    V, J = kin.human(P, B["betas"], B["side"]); RS, RK = kin.robot(P)
    h_th, h_fi, r_th, r_fi = physics.grip_regions(kin)
    sd = lambda pts: sdf(oid, kin.to_obj(P, pts).reshape(Bn, -1, 3)).reshape(Bn, L, -1) * 1000
    dHa, dR = sd(V), sd(RS)
    c = P[..., lay.s("contact")] > 0.5
    q = lambda x: np.percentile(x.cpu().numpy(), [10, 50, 90]).round(1) if x.numel() else "empty"
    hh, rr = c[..., 0] & m, c[..., 1] & m
    print("human holding frames: whole-hand min", q(dHa.min(-1).values[hh]), "thumb pad", q(dHa[..., h_th].min(-1).values[hh]),
          "finger pads", q(dHa[..., h_fi].min(-1).values[hh]))
    print("robot holding frames: whole min", q(dR.min(-1).values[rr]), "thumb", q(dR[..., r_th].min(-1).values[rr]),
          "fingers", q(dR[..., r_fi].min(-1).values[rr]))
    o = P[..., lay.s("o_pos")]; spd = (o[:, 1:] - o[:, :-1]).norm(dim=-1) * 1000; mv = m[:, 1:] & m[:, :-1]
    print("object speed mm/frame", q(spd[mv]), "o_pos sample", o[0, :3].cpu().numpy().round(3))
    mind = torch.minimum(dHa.min(-1).values, dR.min(-1).values)[:, 1:]
    print("moving(>2mm) frames:", int((spd[mv] > 2).sum()), "/", int(mv.sum()), " min hand dist there", q(mind[mv & (spd > 2)]))
    print("  flags in moving frames: h", float(c[:, 1:, 0][mv & (spd > 2)].float().mean()), "r", float(c[:, 1:, 1][mv & (spd > 2)].float().mean()))
    tip = kin.to_obj(P, J[:, :, 16:21]); v = (tip[:, 1:] - tip[:, :-1]).norm(dim=-1) * 1000
    near = sd(J[:, :, 16:21]).abs() < 15
    sel = (hh[:, 1:] & hh[:, :-1])[..., None] & near[:, 1:] & near[:, :-1]
    print("human tip slip mm/frame (held, near)", q(v[sel]))
    print("per clip: seq, direction, frames, h-hold, r-hold")
    for i in range(6):
        print(" ", B["seq"][i], int(B["direction"][i]), int(m[i].sum()), int(hh[i].sum()), int(rr[i].sum()),
              "first-frame min dist h/r", round(float(dHa[i, 0].min()), 1), round(float(dR[i, 0].min()), 1))
