"""
sample.py: generate handovers with a trained model and write them as DexH2R-format folders.

usage (normally through sample_fir.sh):
    python sample.py --ckpt runs/joint_v1/best.pt --data <.../handover_v3> --out runs/joint_v1/samples
                     [--split val] [--n 16] [--k 3] [--tasks gt,gen,robot,human] [--cfg 1.0]

TASKS (each writes its own subfolder of --out)
    gt      the REAL window, written in the same format: the reference to compare against
    gen     generate human + robot + object from the start pose and the conditions   (the main proof of concept)
    robot   the real HUMAN and OBJECT are given, the model generates the ROBOT          (HandX "reaction synthesis")
    human   the real ROBOT and OBJECT are given, the model generates the HUMAN
For every task we use the same clips: --n clips per direction, picked at random with --seed, so a joint run and an
independent run sampled with the same --seed / --n are directly comparable window by window.
--k samples per clip (different starting noise) show diversity.

Output folders: <out>/<task>/<subject>/<object>/<clip>_<h2r|r2h>_<k>/ with <side>_mano.pt, qpos.pt, obj_pose.pt,
motion_info.yaml, sample_info.json. Kiarash's viewer (viz4d) and audit read these directly; quick_metrics.py too.
Also <out>/<task>.npz with all generated windows (normalised and de-normalised) for your own analysis.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import HandoverClips, COND_KEYS 
from model import Denoiser
from layout import agent_columns
from diffusion import Diffusion, start_gamma, agent_gamma
from writer import to_world, sample_dir, write_sample

p = argparse.ArgumentParser(description="Sample the HandX-style CoMotion model")
p.add_argument("--ckpt", required=True, help="best.pt (recommended) or last.pt of a run")
p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--split", default="val"); p.add_argument("--dirs", default="0,1")
p.add_argument("--n", type=int, default=16, help="clips per direction")
p.add_argument("--k", type=int, default=3, help="samples per clip")
p.add_argument("--tasks", default="gt,gen,robot,human")
p.add_argument("--cfg", type=float, default=1.0, help="classifier-free guidance strength (1 = off)")
p.add_argument("--sampler", choices=["ddpm", "renoise"], default="ddpm")
p.add_argument("--batch", type=int, default=48); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
ta = ck["args"]                                                     # the settings the model was trained with
model = Denoiser(ck["D"], layout=ck["layout"], independent=ta["mode"] == "independent", dim=ta["dim"],
                      layers=ta["layers"], heads=ta["heads"], ff=ta["ff"], dropout=0.0).to(dev).eval()
model.load_state_dict(ck["ema"])                                    # always sample with the EMA weights
diff = Diffusion(ta["T"])
ds = HandoverClips(a.data, a.split, L=ta["L"], directions=tuple(int(d) for d in a.dirs.split(",")), train=False)
human, robot, obj = agent_columns(ds.layout)
print(f"{ta['mode']} model, step {ck['step']}, {len(ds)} {a.split} windows", flush=True)

# the same clips for every task and every run: n per direction, chosen with a fixed seed
rng = np.random.default_rng(a.seed)
items = []
for d in sorted(set(ds.direction[ds.clips].tolist())):
    pool = [k for k, i in enumerate(ds.clips) if ds.direction[i] == d]
    items += sorted(rng.choice(pool, size=min(a.n, len(pool)), replace=False).tolist())
jobs = [(k, s) for k in items for s in range(a.k)]                  # (dataset item, sample number)

for task in a.tasks.split(","):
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
            if task == "gen":                                       # only the start pose is known
                gamma = start_gamma(x.shape, dev)
            elif task == "robot":                                   # human + object known at every frame
                gamma = agent_gamma(x.shape, human + obj, dev)
            elif task == "human":                                   # robot + object known at every frame
                gamma = agent_gamma(x.shape, robot + obj, dev)
            else:
                sys.exit(f"unknown task {task}")
            xs = diff.sample(model, cond, x[:, 0], x.shape, mask=mask, cfg=a.cfg, known=x, gamma=gamma,
                             sampler=a.sampler, generator=gen)
            if task != "gen":                                       # the given agent is copied exactly at the end
                xs = torch.where(gamma > 0, x, xs)
        real = ds.denormalise(xs).cpu().numpy()
        for (k, s), it, f_norm, f in zip(chunk, items_, xs.cpu().numpy(), real):
            i = int(it["clip"]); m = ds.clip_meta(i)
            n = int(it["mask"].sum())                               # drop the padding frames
            direction = int(ds.direction[i])
            info = {"seq": str(ds.seq[i]), "direction": "R->H" if direction else "H->R", "task": task, "sample": s,
                    "window_start": int(it["start_frame"]), "frames": n, "ckpt": str(a.ckpt), "step": ck["step"],
                    "mode": ta["mode"], "cfg": a.cfg, "sampler": a.sampler}
            grasp = int(np.clip(int(ds.grasp[i]) - int(it["start_frame"]), 0, n - 1))
            write_sample(sample_dir(a.out, task, m, direction, s), to_world(f[:n], m, ds.layout), grasp, info)
            all_norm.append(f_norm); all_real.append(f); all_info.append(info)
        print(f"{task}: {min(b0 + a.batch, len(jobs))}/{len(jobs)}", flush=True)
    np.savez_compressed(Path(a.out) / f"{task}.npz", norm=np.stack(all_norm), real=np.stack(all_real),
                        info=np.array([json.dumps(i) for i in all_info]))
print("wrote", a.out)
