"""
Train HandX style diffusion model on the Handover dataset.

usage:
    python train.py --data <.../handover_v3> --out <.../runs/joint_v1> --mode joint
    python train.py --data <.../handover_v3> --out <.../runs/indep_v1> --mode independent
Re-running the same command RESUMES from <out>/last.pt


One training step:
    - Take a batch of 64 handover windows
    - diffusion.loss(): add random noise, network guesses the clean window, compute loss
    - backprop
    - AdamW
    -update EMA weights
"""

import argparse, copy, json, math, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import HandoverClips, COND_KEYS, to_device
from model import Denoiser
from diffusion import Diffusion

p = argparse.ArgumentParser(description="Train the HandX-style CoMotion diffusion model")
p.add_argument("--data", required=True, help="path to handover_v3/")
p.add_argument("--out", required=True, help="run folder (created; resumes if it has last.pt)")
p.add_argument("--mode", choices=["joint", "independent"], default="joint")

# model size (From HandX Table B: 8 layers, width 384, 6 heads, feed forward 1536 for smaller size model instead)
p.add_argument("--dim", type=int, default=384); p.add_argument("--layers", type=int, default=8)
p.add_argument("--heads", type=int, default=6); p.add_argument("--ff", type=int, default=1536)
p.add_argument("--dropout", type=float, default=0.1)

# data and diffusion
p.add_argument("--L", type=int, default=160, help="frames per window")
p.add_argument("--T", type=int, default=400, help="number of noise levels")
p.add_argument("--dirs", default="0,1", help="directions to train on: 0 = H->R, 1 = R->H")

# optimisation
p.add_argument("--batch", type=int, default=64); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--wd", type=float, default=0.01); p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--steps", type=int, default=60000); p.add_argument("--ema", type=float, default=0.9999)
p.add_argument("--p_uncond", type=float, default=0.1, help="fraction of clips trained without conditions (for CFG)")
p.add_argument("--w_vel", type=float, default=1.0, help="weight of the velocity (smoothness) loss")
p.add_argument("--amp", type=int, default=1, help="1 = bf16 mixed precision on GPU")

# bookkeeping
p.add_argument("--log_every", type=int, default=100); p.add_argument("--val_every", type=int, default=2000)
p.add_argument("--val_batches", type=int, default=20); p.add_argument("--ckpt_every", type=int, default=2000)
p.add_argument("--workers", type=int, default=5); p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_minutes", type=float, default=0, help="save and stop after this many minutes (0 = never); "
               "set it a few minutes below the Slurm time limit, then resubmit to continue")
a = p.parse_args()

t_start = time.time()
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dirs = tuple(int(d) for d in a.dirs.split(","))

# data
train_ds = HandoverClips(a.data, "train", L=a.L, directions=dirs, train=True)
val_ds = HandoverClips(a.data, "val", L=a.L, directions=dirs, train=False)
train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                      persistent_workers=a.workers > 0, pin_memory=dev == "cuda")

model = Denoiser(train_ds.D, layout=train_ds.layout, independent=a.mode == "independent", dim=a.dim,
                      layers=a.layers, heads=a.heads, ff=a.ff, dropout=a.dropout).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
diff = Diffusion(a.T)
n_params = sum(x.numel() for x in model.parameters()) / 1e6

step, best = 0, float("inf")
if (out / "last.pt").exists():                                     # resume from last.pt
    ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
    if ck["args"]["mode"] != a.mode:
        sys.exit(f"{out}/last.pt was trained with --mode {ck['args']['mode']}; use another --out")

    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])

    step, best = ck["step"], ck.get("best", float("inf"))
    print(f"resumed from step {step}", flush=True)

json.dump({**vars(a), "D": train_ds.D, "layout": train_ds.layout, "params_M": n_params}, open(out / "config.json", "w"), indent=1)
print(f"mode {a.mode} | {n_params:.1f} M parameters | train {len(train_ds)} windows | val {len(val_ds)} | "
      f"device {dev} | {len(train_ds) // a.batch} steps per epoch", flush=True)

def amp_ctx():
    """
    Returns a context manager for mixed precision training if requested.
    """
    if a.amp and dev == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        return torch.autocast(device_type="cpu", enabled=False)

@torch.no_grad()
def validate(net):
    """Average validation loss with fixed noise and timesteps (same every time, so the curve is comparable)."""
    net.eval()
    dl = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=2)
    tot, n = torch.zeros(2), 0
    for j, b in enumerate(dl):
        if j == a.val_batches:
            break
        b = to_device(b, dev)
        g = torch.Generator(device=dev).manual_seed(1000 + j)
        with amp_ctx():
            _, parts = diff.loss(net, b["x"], {k: b[k] for k in COND_KEYS}, b["mask"], p_uncond=0.0, w_vel=a.w_vel, generator=g)
        tot += torch.stack([parts["x0"].float().cpu(), parts["vel"].float().cpu()]); n += 1
    net.train()
    return (tot / max(n, 1)).tolist()


def save(path, full=True):
    ck = {"ema": ema.state_dict(), "step": step, "args": vars(a), "D": train_ds.D, "layout": train_ds.layout, "best": best}
    if full:
        ck.update(model=model.state_dict(), opt=opt.state_dict())
    tmp = path.with_suffix(".tmp"); torch.save(ck, tmp); tmp.replace(path)

log = open(out / "log.jsonl", "a")
model.train()
running, k, t_log, stop = torch.zeros(2, device=dev), 0, time.time(), False
while step < a.steps and not stop:
    for b in train_dl:
        b = to_device(b, dev)
        for group in opt.param_groups:                                     # linear warm-up of the learning rate
            group["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
        with amp_ctx():
            loss, parts = diff.loss(model, b["x"], {k_: b[k_] for k_ in COND_KEYS}, b["mask"], a.p_uncond, a.w_vel)
        opt.zero_grad(set_to_none=True)
        loss.backward()                                                    # 
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # clip the gradient norm because it can explode
        opt.step(); step += 1
        with torch.no_grad():                                              # EMA update (warm-up: faster at start)
            decay = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        running += torch.stack([parts["x0"].float(), parts["vel"].float()]); k += 1  

        if step % a.log_every == 0 or step == a.steps:
            r = (running / k).tolist(); running.zero_(); k = 0
            if not all(math.isfinite(v) for v in r):
                save(out / "crashed.pt")
                sys.exit(f"loss became {r} at step {step}; state saved to crashed.pt. Try lower --lr")
            rec = {"step": step, "x0": round(r[0], 5), "vel": round(r[1], 5), "gnorm": round(float(gnorm), 3),
                   "lr": opt.param_groups[0]["lr"], "steps_per_s": round(a.log_every / (time.time() - t_log), 2),
                   "min": round((time.time() - t_start) / 60, 1)}
            t_log = time.time()
            if step % a.val_every == 0 or step == a.steps:
                v = validate(ema)
                rec.update(val_x0=round(v[0], 5), val_vel=round(v[1], 5))
                if v[0] < best:
                    best = v[0]; save(out / "best.pt", full=False); rec["best"] = True
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            save(out / "last.pt")
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            save(out / "last.pt"); stop = True
            print(f"time limit: saved at step {step}; resubmit the same command to continue", flush=True)
            break
        if step >= a.steps:
            break
print("done" if step >= a.steps else "stopped", step, flush=True)