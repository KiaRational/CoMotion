"""Sample from a trained CoMotion model and write DexH2R-format tracks (viewable with viz4d, scorable with the audit).

modes (comma list):
  joint   generate human + robot + object from the start pose (frame 0) and the conditions
  robot   given the recorded human + object, generate the robot          (imputation)
  human   given the recorded robot + object, generate the human          (imputation)
  gt      the ground-truth window itself (reference)
Every window is sampled in both directions (H->R as recorded, R->H = reversed); R->H samples are flipped back to
recorded time order on disk so the audit's phase logic applies, and `sample_info.json` records the direction.
Output: <out>/<mode>/<subj>/<obj>/<idx>_<dir>_<k>/{<side>_mano.pt, qpos.pt, obj_pose.pt, motion_info.yaml, sample_info.json}
usage: python sample.py --ckpt <run>/last.pt --data <data_dir> --out <dir> [--split val] [--n 16] [--modes joint,robot,gt]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "preprocess" / "07_build_dataset")]
from dataset import HandoverDataset  # noqa: E402
from diffusion import Diffusion  # noqa: E402
from features import Layout, to_world_tracks, known_mask, net_kwargs, MODES  # noqa: E402
import networks  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--split", default="val"); p.add_argument("--n", type=int, default=16); p.add_argument("--k", type=int, default=1)
p.add_argument("--modes", default="gt,joint,robot,human"); p.add_argument("--cfg", type=float, default=1.0)
p.add_argument("--batch", type=int, default=32); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location=dev, weights_only=False); args = ck["args"]
lay = Layout(a.data)
net = networks.build(args["arch"], lay.D, **net_kwargs(args, lay)).to(dev).eval(); net.load_state_dict(ck["ema"])
diff = Diffusion(args["T"])
ds = HandoverDataset(a.data, a.split, L=args["L"], reverse="both", train=False)
meta = json.load(open(Path(a.data) / f"{a.split}_meta.json"))
rng = np.random.default_rng(a.seed)
seq_ids = rng.choice(sorted(set(i for i, _ in ds.items)), size=min(a.n, len(ds.idx)), replace=False)
items = [j for j, (i, _) in enumerate(ds.items) if i in set(seq_ids)]  # both directions of each chosen window
out = Path(a.out); torch.manual_seed(a.seed)
summary = []

for mode in a.modes.split(","):
    for b0 in range(0, len(items), a.batch):
        batch = [ds[j] for j in items[b0:b0 + a.batch] for _ in range(a.k)]
        B = {k: (torch.stack([x[k] for x in batch]).to(dev) if torch.is_tensor(batch[0][k]) else [x[k] for x in batch]) for k in batch[0]}
        x = B["x"]
        if mode == "gt":
            xs = x
        else:
            mode_t = torch.full((len(x),), MODES[mode], device=dev)
            km = known_mask(lay, mode_t, x.shape, start=bool(args.get("start", 1)))  # start pose (+ given agent)
            xs = diff.sample(net, B, x.shape, mask=B["mask"], known=x, known_mask=km, cfg=a.cfg)
        xs = ds.denormalise(xs).cpu().numpy()
        for n, it in enumerate(batch):
            i = int(np.where(ds.seq == it["seq"])[0][0]); m = meta[i]
            L = int(it["mask"].sum()); f = xs[n, :L]
            rev = int(it["direction"])
            if rev:
                f = f[::-1].copy()  # back to recorded time order
            subj, obj, idx = m["seq"].split("/")
            d = out / mode / subj / obj / f"{idx}_{'r2h' if rev else 'h2r'}_{n % a.k}"
            d.mkdir(parents=True, exist_ok=True)
            for name, tens in to_world_tracks(f, m).items():
                torch.save(tens, d / name)
            g = int(np.clip(m["grasp"] - it["start"], 0, L - 1))
            (d / "motion_info.yaml").write_text(f"grasp_begin_frame_index: {g}\n")
            json.dump({"seq": m["seq"], "mode": mode, "direction": "R->H" if rev else "H->R", "start": it["start"], "L": L,
                       "ckpt": str(a.ckpt), "step": ck["step"], "cfg": a.cfg}, open(d / "sample_info.json", "w"))
        print(f"{mode}: {min(b0 + a.batch, len(items))}/{len(items)} windows", flush=True)
print("wrote", out)
