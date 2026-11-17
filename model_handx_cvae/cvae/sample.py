"""
Generate handovers with a trained CVAE and write them as DexH2R-format folders

usage:
    python model/cvae/sample.py --ckpt runs/cvae_v1/best.pt --data <.../handover_v3> --out runs/cvae_v1/samples [--split val] [--n 16] [--k 3] [--tasks gt,gen] [--temperature 1.0]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))     # model/: data.py, model.py, writer.py, ...
sys.path.insert(0, str(HERE))            # model/cvae/: network.py
from data import HandoverClips, COND_KEYS
from network import CVAE
from writer import to_world, sample_dir, write_sample

p = argparse.ArgumentParser(description="Sample the CoMotion CVAE")
p.add_argument("--ckpt", required=True, help="best.pt or last.pt of a CVAE run")
p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--split", default="val"); p.add_argument("--dirs", default="0,1")
p.add_argument("--n", type=int, default=16, help="clips per direction")
p.add_argument("--k", type=int, default=3, help="samples per clip")
p.add_argument("--tasks", default="gt,gen")
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--batch", type=int, default=48); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
ta = ck["args"]
if ta.get("mode") != "cvae":
    sys.exit(f"{a.ckpt} is not a CVAE checkpoint (mode {ta.get('mode')}); use model/sample.py for diffusion runs")
model = CVAE(ck["D"], dim=ta["dim"], enc_layers=ta["enc_layers"], dec_layers=ta["dec_layers"], heads=ta["heads"],
             ff=ta["ff"], dropout=0.0, latent=ta["latent"]).to(dev).eval()
model.load_state_dict(ck["ema"])
ds = HandoverClips(a.data, a.split, L=ta["L"], directions=tuple(int(d) for d in a.dirs.split(",")), train=False)
print(f"cvae model, step {ck['step']}, {len(ds)} {a.split} windows", flush=True)

# same clip selection as model/sample.py
rng = np.random.default_rng(a.seed)
items = []
for d in sorted(set(ds.direction[ds.clips].tolist())):
    pool = [k for k, i in enumerate(ds.clips) if ds.direction[i] == d]
    items += sorted(rng.choice(pool, size=min(a.n, len(pool)), replace=False).tolist())
jobs = [(k, s) for k in items for s in range(a.k)]

for task in a.tasks.split(","):
    if task not in ("gt", "gen"):
        sys.exit(f"unknown task {task} (the CVAE supports gt, gen)")
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    all_norm, all_real, all_info = [], [], []
    for b0 in range(0, len(jobs), a.batch):
        chunk = jobs[b0:b0 + a.batch]
        items_ = [ds[k] for k, _ in chunk]
        B = {key: torch.stack([torch.as_tensor(it[key]) for it in items_]).to(dev) for key in ("x", "mask", *COND_KEYS)}
        x, mask, cond = B["x"], B["mask"], {key: B[key] for key in COND_KEYS}
        if task == "gt":
            xs = x
        else:
            xs = model.sample(cond, x[:, 0], x.shape[1], mask, temperature=a.temperature, generator=gen)
        real = ds.denormalise(xs).cpu().numpy()
        for (k, s), it, f_norm, f in zip(chunk, items_, xs.cpu().numpy(), real):
            i = int(it["clip"]); m = ds.clip_meta(i)
            n = int(it["mask"].sum())
            direction = int(ds.direction[i])
            info = {"seq": str(ds.seq[i]), "direction": "R->H" if direction else "H->R", "task": task, "sample": s,
                    "window_start": int(it["start_frame"]), "frames": n, "ckpt": str(a.ckpt), "step": ck["step"],
                    "mode": "cvae", "temperature": a.temperature}
            grasp = int(np.clip(int(ds.grasp[i]) - int(it["start_frame"]), 0, n - 1))
            write_sample(sample_dir(a.out, task, m, direction, s), to_world(f[:n], m, ds.layout), grasp, info)
            all_norm.append(f_norm); all_real.append(f); all_info.append(info)
        print(f"{task}: {min(b0 + a.batch, len(jobs))}/{len(jobs)}", flush=True)
    np.savez_compressed(Path(a.out) / f"{task}.npz", norm=np.stack(all_norm), real=np.stack(all_real),
                        info=np.array([json.dumps(i) for i in all_info]))
print("wrote", a.out)
