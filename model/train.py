"""Train the CoMotion joint human / robot / object handover diffusion model.

Network input per sample: x_t [L,303] (human, robot, object streams; given parts enter clean), timestep, handover
direction, hand side, MANO betas, object BPS + radius, object point cloud + normals (interact arch), and
  * the START POSE: frame 0 (human hand, robot hand, object) is always given (--start 1)
  * with p_known: one agent stream is given for the whole window (human+object -> generate robot, or robot+object ->
    generate human); otherwise everything after frame 0 is generated jointly
loss (only on generated parts, padding excluded)
     = MSE(x0_hat, x0) + w_vel * MSE(diff x0_hat, diff x0)
     + w_rig * contact-rigidity [cm] (object fixed in the holding hand frame)
     + w_dm * human-robot distance map [cm] (21 hand joints x 6 robot keypoints, pairs closer than 30 cm)
Conditions (direction, side, betas, object shape, start token) are dropped jointly with p_uncond for CFG.
Training windows are randomly time-reversed (R->H) with p = 0.5 by the dataset.
usage: python train.py --data <data_dir> --out <run_dir> [--arch unet|transformer|interact] [--steps N] ...  (resumable)
"""
import argparse, copy, json, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "preprocess" / "07_build_dataset")]
from dataset import HandoverDataset  # noqa: E402
from diffusion import Diffusion  # noqa: E402
from features import Layout, rigidity_loss, distance_map_loss, net_kwargs, known_mask  # noqa: E402
import networks  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--arch", default="unet"); p.add_argument("--base", type=int, default=256)
p.add_argument("--mults", default="1,2,2"); p.add_argument("--dim", type=int, default=512); p.add_argument("--layers", type=int, default=8)
p.add_argument("--L", type=int, default=160); p.add_argument("--T", type=int, default=400)
p.add_argument("--batch", type=int, default=64); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--steps", type=int, default=200000); p.add_argument("--ema", type=float, default=0.9999)
p.add_argument("--w_vel", type=float, default=1.0); p.add_argument("--w_rig", type=float, default=0.1)
p.add_argument("--p_uncond", type=float, default=0.1)
p.add_argument("--start", type=int, default=1, help="condition on the first frame (start pose of human, robot, object)")
p.add_argument("--p_known", type=float, default=0.5,
               help="fraction of samples where one agent (human or robot, + object) is given clean -> trains robot|human, human|robot")
p.add_argument("--w_dm", type=float, default=0.1, help="human-robot distance-map loss (cm), pairs closer than 30 cm")
p.add_argument("--n_pts", type=int, default=64)
p.add_argument("--log_every", type=int, default=200); p.add_argument("--val_every", type=int, default=2000)
p.add_argument("--ckpt_every", type=int, default=10000); p.add_argument("--workers", type=int, default=4)
a = p.parse_args()

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = "cuda" if torch.cuda.is_available() else "cpu"
lay = Layout(a.data)
tr = HandoverDataset(a.data, "train", L=a.L, reverse="random", train=True)
va = HandoverDataset(a.data, "val", L=a.L, reverse="both", train=False)
dl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
model = networks.build(a.arch, lay.D, **net_kwargs(a, lay)).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
diff = Diffusion(a.T)
mean, std = torch.tensor(tr.mean, device=dev), torch.tensor(tr.std, device=dev)
c_idx = slice(*lay.L["contact"])
step = 0
if (out / "last.pt").exists():
    ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    print(f"resumed at step {step}", flush=True)
json.dump({**vars(a), "D": lay.D, "params_M": sum(x.numel() for x in model.parameters()) / 1e6}, open(out / "config.json", "w"), indent=1)
print(f"{a.arch}: {sum(x.numel() for x in model.parameters()) / 1e6:.1f} M params | train {len(tr)} windows | val {len(va)}", flush=True)


def to_dev(b):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def losses(net, b, drop):
    x0, m = b["x"], b["mask"]
    B = len(x0)
    t = torch.randint(0, diff.T, (B,), device=dev)
    # which agents are given: 0 = none (joint generation), 1 = human + object given, 2 = robot + object given
    r = torch.rand(B, device=dev)
    mode = torch.where(r < a.p_known / 2, 1, torch.where(r < a.p_known, 2, 0))
    km = known_mask(lay, mode, x0.shape, start=bool(a.start))
    xt = torch.where(km > 0, x0, diff.q_sample(x0, t))  # given parts enter clean, as at sampling time
    xh = net(xt, t, {**b, "known_mask": km}, drop=drop, mask=m)
    w = m[..., None] * (1 - km)  # loss only on what had to be generated
    l_x = ((xh - x0) ** 2 * w).sum() / w.sum().clamp(min=1)
    wv = w[:, 1:] * w[:, :-1]
    l_v = (((xh[:, 1:] - xh[:, :-1]) - (x0[:, 1:] - x0[:, :-1])) ** 2 * wv).sum() / wv.sum().clamp(min=1)
    xd, x0d = xh * std + mean, x0 * std + mean
    l_r = rigidity_loss(xd, x0d[..., c_idx], m, lay)
    l_d = distance_map_loss(xd, x0d, m, lay)
    return l_x, l_v, l_r, l_d


@torch.no_grad()
def validate(net, n_batches=20):
    net.eval(); tot = torch.zeros(4, device=dev); n = 0
    g = torch.Generator().manual_seed(0)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if dev == "cuda" else None)  # fixed val noise, keep train RNG
    for b in DataLoader(va, batch_size=a.batch, shuffle=True, generator=g, num_workers=2):
        torch.manual_seed(n)
        tot += torch.stack(losses(net, to_dev(b), drop=False)); n += 1
        if n == n_batches:
            break
    net.train()
    torch.set_rng_state(rng[0])
    if rng[1] is not None:
        torch.cuda.set_rng_state_all(rng[1])
    return (tot / n).tolist()


log = open(out / "log.jsonl", "a"); t0 = time.time(); run = torch.zeros(4, device=dev); k = 0
model.train()
while step < a.steps:
    for b in dl:
        b = to_dev(b)
        drop = torch.rand(len(b["x"]), device=dev) < a.p_uncond
        l_x, l_v, l_r, l_d = losses(model, b, drop)
        loss = l_x + a.w_vel * l_v + a.w_rig * l_r + a.w_dm * l_d
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        run += torch.stack([l_x.detach(), l_v.detach(), l_r.detach(), l_d.detach()]); k += 1
        if step % a.log_every == 0:
            r = (run / k).tolist(); run.zero_(); k = 0
            rec = {"step": step, "x0": r[0], "vel": r[1], "rig_cm": r[2], "dm_cm": r[3], "gnorm": float(gn), "sec": round(time.time() - t0)}
            if step % a.val_every == 0:
                v, ve = validate(model), validate(ema)
                rec.update(val_x0=v[0], val_vel=v[1], val_rig_cm=v[2], val_dm_cm=v[3], ema_val_x0=ve[0], ema_val_rig_cm=ve[2], ema_val_dm_cm=ve[3])
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}
            torch.save(ck, out / "last.tmp"); (out / "last.tmp").rename(out / "last.pt")
            if step % (5 * a.ckpt_every) == 0:
                torch.save({"ema": ema.state_dict(), "step": step, "args": vars(a)}, out / f"ema_{step}.pt")
        if step >= a.steps:
            break
print("done", step, flush=True)
