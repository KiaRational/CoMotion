"""
Train the CVAE on the Handover dataset.
usage:
    python model/cvae/train.py --data <.../handover_v3> --out <.../runs/cvae_v1>
Re-running the same command resumes from <out>/last.pt

One training step:
    - take a batch of 64 handover windows
    - cvae_loss(): encode the real window -> z, decode z -> window, compute reconstruction + velocity + beta * KL
    - backprop, AdamW, EMA update
beta is warmed up linearly from 0 to --beta over --kl_warmup steps so that early on the decoder learns to use z, and not towards N(0, I)

"""

import argparse, copy, json, math, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))     # model/: data.py, model.py, writer.py, ...
sys.path.insert(0, str(HERE))            # model/cvae/: network.py
from data import HandoverClips, COND_KEYS, to_device
from network import CVAE, cvae_loss

p = argparse.ArgumentParser(description="Train the CoMotion CVAE")
p.add_argument("--data", required=True, help="path to handover_v3/")
p.add_argument("--out", required=True, help="run folder (created; resumes if it has last.pt)")

# model size: same width as the diffusion model; 4 encoder + 8 decoder layers
p.add_argument("--dim", type=int, default=384); p.add_argument("--enc_layers", type=int, default=4)
p.add_argument("--dec_layers", type=int, default=8); p.add_argument("--heads", type=int, default=6)
p.add_argument("--ff", type=int, default=1536); p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--latent", type=int, default=64, help="size of z")

# data and loss
p.add_argument("--L", type=int, default=160, help="frames per window")
p.add_argument("--dirs", default="0,1", help="directions to train on: 0 = H->R, 1 = R->H")
p.add_argument("--beta", type=float, default=1e-4, help="final KL weight")
p.add_argument("--kl_warmup", type=int, default=10000, help="steps to ramp beta from 0 to --beta")
p.add_argument("--w_vel", type=float, default=1.0, help="weight of the velocity (smoothness) loss")

# optimisation
p.add_argument("--batch", type=int, default=64); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--wd", type=float, default=0.01); p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--steps", type=int, default=60000); p.add_argument("--ema", type=float, default=0.9999)
p.add_argument("--amp", type=int, default=1, help="1 = bf16 mixed precision on GPU")

# bookkeeping
p.add_argument("--log_every", type=int, default=100); p.add_argument("--val_every", type=int, default=2000)
p.add_argument("--val_batches", type=int, default=20); p.add_argument("--ckpt_every", type=int, default=2000)
p.add_argument("--workers", type=int, default=5); p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_minutes", type=float, default=0, help="save and stop after this many minutes (0 = never)")
a = p.parse_args()
a.mode = "cvae"                                                     # recorded in checkpoints / sample_info.json

t_start = time.time()
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dirs = tuple(int(d) for d in a.dirs.split(","))

train_ds = HandoverClips(a.data, "train", L=a.L, directions=dirs, train=True)
val_ds = HandoverClips(a.data, "val", L=a.L, directions=dirs, train=False)
train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                      persistent_workers=a.workers > 0, pin_memory=dev == "cuda")

model = CVAE(train_ds.D, dim=a.dim, enc_layers=a.enc_layers, dec_layers=a.dec_layers, heads=a.heads, ff=a.ff,
             dropout=a.dropout, latent=a.latent).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
n_params = sum(x.numel() for x in model.parameters()) / 1e6

step, best = 0, float("inf")
if (out / "last.pt").exists():
    ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
    if ck["args"].get("mode") != "cvae":
        sys.exit(f"{out}/last.pt is not a CVAE run; use another --out")
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    step, best = ck["step"], ck.get("best", float("inf"))
    print(f"resumed from step {step}", flush=True)

json.dump({**vars(a), "D": train_ds.D, "layout": train_ds.layout, "params_M": n_params},
          open(out / "config.json", "w"), indent=1)
print(f"mode cvae | {n_params:.1f} M parameters | train {len(train_ds)} windows | val {len(val_ds)} | "
      f"device {dev} | {len(train_ds) // a.batch} steps per epoch", flush=True)


def amp_ctx():
    if a.amp and dev == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def beta_at(s):
    return a.beta * min(1.0, s / max(1, a.kl_warmup))


@torch.no_grad()
def validate(net):
    """
    Validate the model on the validation set.
    Returns [x0, vel, kl, prior].
    """
    net.eval()
    dl = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=min(2, a.workers))
    tot, n = torch.zeros(4), 0
    for j, b in enumerate(dl):
        if j == a.val_batches:
            break
        b = to_device(b, dev)
        cond = {k: b[k] for k in COND_KEYS}
        g = torch.Generator(device=dev).manual_seed(1000 + j)
        with amp_ctx():
            _, parts = cvae_loss(net, b["x"], cond, b["mask"], beta=0.0, w_vel=a.w_vel, generator=g)
            xp = net.sample(cond, b["x"][:, 0], b["x"].shape[1], b["mask"], generator=g)
        w = b["mask"][..., None].expand_as(b["x"])
        prior = ((xp.float() - b["x"]) ** 2 * w).sum() / w.sum().clamp(min=1)
        tot += torch.stack([parts["x0"].float().cpu(), parts["vel"].float().cpu(), parts["kl"].float().cpu(),
                            prior.float().cpu()]); n += 1
    net.train()
    return (tot / max(n, 1)).tolist()


def save(path, full=True):
    ck = {"ema": ema.state_dict(), "step": step, "args": vars(a), "D": train_ds.D, "layout": train_ds.layout,
          "best": best}
    if full:
        ck.update(model=model.state_dict(), opt=opt.state_dict())
    tmp = path.with_suffix(".tmp"); torch.save(ck, tmp); tmp.replace(path)


log = open(out / "log.jsonl", "a")
model.train()
running, k, t_log, stop = torch.zeros(3, device=dev), 0, time.time(), False
while step < a.steps and not stop:
    for b in train_dl:
        b = to_device(b, dev)
        for group in opt.param_groups:
            group["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
        beta = beta_at(step)
        with amp_ctx():
            loss, parts = cvae_loss(model, b["x"], {k_: b[k_] for k_ in COND_KEYS}, b["mask"], beta, a.w_vel)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        with torch.no_grad():
            decay = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        running += torch.stack([parts["x0"].float(), parts["vel"].float(), parts["kl"].float()]); k += 1

        if step % a.log_every == 0 or step == a.steps:
            r = (running / k).tolist(); running.zero_()
            k = 0
            if not all(math.isfinite(v) for v in r):
                save(out / "crashed.pt")
                sys.exit(f"loss became {r} at step {step}; state saved to crashed.pt. Try lower --lr")
            rec = {"step": step, "x0": round(r[0], 5), "vel": round(r[1], 5), "kl": round(r[2], 2),
                   "beta": beta, "gnorm": round(float(gnorm), 3), "lr": opt.param_groups[0]["lr"],
                   "steps_per_s": round(a.log_every / (time.time() - t_log), 2),
                   "min": round((time.time() - t_start) / 60, 1)}
            t_log = time.time()
            if step % a.val_every == 0 or step == a.steps:
                v = validate(ema)
                rec.update(val_x0=round(v[0], 5), val_vel=round(v[1], 5), val_kl=round(v[2], 2),
                           val_prior=round(v[3], 5))
                score = v[0] + a.w_vel * v[1] + a.beta * v[2]             # validation loss at the FINAL beta
                if step >= a.kl_warmup and score < best:                  # only once beta has reached its value
                    best = score; save(out / "best.pt", full=False); rec["best"] = True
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
