"""Train the CoMotion joint human / robot / object handover diffusion model.

State (--rep):
  params (default)  141-D per frame: MANO root + 6D orient + 15x6D finger rotations, Shadow palm pos + 6D + 22 joints,
                    object pos + 6D, 2 contact flags. Joints, keypoints, distances and physics are DERIVED from it by
                    differentiable kinematics (physics.py), so the hand cannot disagree with itself.
  full              the 303-D v2 features (joints / distance vectors predicted separately; the v0 models)
Network input: x_t (given parts clean), timestep, direction, hand side, MANO betas, object BPS + radius; the START POSE
(frame 0) is always given (--start 1); with p_known one agent stream (human+object or robot+object) is given for the window.
Loss (only on generated parts, padding excluded):
  MSE(x0_hat, x0) + w_vel * velocity MSE + w_rig * contact rigidity [cm] + w_dm * human-robot distance map [cm]
  params rep, from derived geometry:  w_geo * joints/keypoints vs GT [cm^2] + w_dist * joint->object distance vs GT [cm^2]
    + low-noise-weighted physics: w_pen * penetration [mm^2] + w_con * holding hand must touch [mm^2 beyond 5 mm]
    + w_clear * human-robot clearance [mm^2]
  (penetration pushes out; contact + distance pull in -> no incentive to hover)
Keeps best.pt (EMA, lowest validation x0 loss) besides last.pt. Resumable.
usage: python train.py --data <data_dir> --out <run_dir> [--arch unet|transformer] [--rep params|full] ...
"""
import argparse, copy, json, math, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "preprocess" / "07_build_dataset")]
from dataset import HandoverDataset  # noqa: E402
from diffusion import make as make_process  # noqa: E402
from features import Layout, rigidity_loss, hold_losses, distance_map_loss, net_kwargs, known_mask, indep_masks  # noqa: E402
import networks  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--rep", default="params", choices=["params", "full"])
p.add_argument("--arch", default="transformer"); p.add_argument("--base", type=int, default=256)
p.add_argument("--mults", default="1,2,2"); p.add_argument("--dim", type=int, default=512); p.add_argument("--layers", type=int, default=8)
p.add_argument("--L", type=int, default=160); p.add_argument("--T", type=int, default=400)
p.add_argument("--objective", default="ddpm", choices=["ddpm", "fm"], help="fm: flow matching (x0-pred, Euler sampling)")
p.add_argument("--fm_steps", type=int, default=50, help="fm: sampling steps")
p.add_argument("--batch", type=int, default=64); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--steps", type=int, default=80000); p.add_argument("--ema", type=float, default=0.9999)
p.add_argument("--w_vel", type=float, default=1.0); p.add_argument("--w_rig", type=float, default=0.1)
p.add_argument("--w_dm", type=float, default=0.1, help="human-robot distance map (cm), pairs closer than 30 cm")
p.add_argument("--w_geo", type=float, default=0.02, help="params rep: derived joints/keypoints vs GT (cm^2)")
p.add_argument("--w_dist", type=float, default=0.02, help="params rep: joint->object signed distance vs GT (cm^2)")
p.add_argument("--w_pen", type=float, default=2e-3, help="params rep: penetration (mm^2)")
p.add_argument("--w_con", type=float, default=2e-3, help="params rep: holding hand touches the object (mm^2)")
p.add_argument("--w_clear", type=float, default=1e-3, help="params rep: human-robot clearance (mm^2)")
p.add_argument("--w_hold", type=float, default=0.0, help="in-hand rigidity: object pose in the holding hand frame must not change (deg + cm)")
p.add_argument("--w_rest", type=float, default=0.0, help="object must stay still while nobody holds it (cm + deg/10)")
p.add_argument("--w_grasp", type=float, default=0.0, help="multi-finger grasp: fingers touching in the recorded grasp must touch (mm^2, floor = recorded gap)")
p.add_argument("--sel_w", type=float, default=0.0, help="best.pt = min EMA val x0 + sel_w * (contact + grasp): select on grasp quality on unseen windows too")
p.add_argument("--ema_every", type=int, default=0, help="also save ema_<step>.pt every N steps")
p.add_argument("--aug_yaw", type=float, default=0.0, help="training augmentation: rotate the whole scene about the up axis (z) by U(-a,a) deg")
p.add_argument("--aug_trans", type=float, default=0.0, help="training augmentation: shift the whole scene by U(-a,a) m in x,y (z: a/2)")
p.add_argument("--init", default="", help="fine-tune: start from this checkpoint (model + ema weights; fresh optimiser, step 0)")
p.add_argument("--phys_t", type=float, default=0.5, help="physics weight ramps from 1 at t=0 to 0 at t=phys_t*T")
p.add_argument("--p_uncond", type=float, default=0.1)
p.add_argument("--start", type=int, default=1, help="condition on the first frame (start pose of human, robot, object)")
p.add_argument("--p_known", type=float, default=0.5,
               help="fraction of samples where one agent (human or robot, + object) is given clean -> trains robot|human, human|robot")
p.add_argument("--n_pts", type=int, default=64)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--log_every", type=int, default=200); p.add_argument("--val_every", type=int, default=2000)
p.add_argument("--ckpt_every", type=int, default=10000); p.add_argument("--workers", type=int, default=4)
p.add_argument("--mano", default="/scratch/kghasemz/PCGML/DexH2R/GraspAndMotionet/visualize_dataset/mano_model_np")
p.add_argument("--dexh2r", default="/scratch/kghasemz/PCGML/DexH2R/GraspAndMotionet")
p.add_argument("--stream", default="", choices=["", "human", "robot", "object"],
               help="independent-motion baseline: generate ONLY this agent; the other agents are hidden from the network "
                    "after frame 0 (start pose stays given). Physics losses still use the ground-truth other agents.")
a = p.parse_args()

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = "cuda" if torch.cuda.is_available() else "cpu"
full_lay = Layout(a.data)
tr = HandoverDataset(a.data, "train", L=a.L, reverse="random", train=True)
va = HandoverDataset(a.data, "val", L=a.L, reverse="both", train=False)
dl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
mean_f, std_f = torch.tensor(tr.mean, device=dev), torch.tensor(tr.std, device=dev)
if a.rep == "params":
    import physics
    lay = physics.ParamLayout(full_lay.L)
    cols = torch.tensor(lay.cols, device=dev)
    kin = physics.Kinematics(a.mano, a.dexh2r, dev); kin.lay = lay
    sdf = physics.SDFBank(Path(a.data) / "sdf_grids.npz", dev)
else:
    lay, cols = full_lay, torch.arange(full_lay.D, device=dev)
mean, std = mean_f[cols], std_f[cols]
kw = net_kwargs(a, lay)
if a.arch == "transformer":
    kw["dropout"] = a.dropout
model = networks.build(a.arch, lay.D, **kw).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
diff = make_process(vars(a))
c_idx = slice(*lay.L["contact"])
step, best = 0, float("inf")
if (out / "last.pt").exists():
    ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    best = ck.get("best", best)
    print(f"resumed at step {step}", flush=True)
elif a.init:  # fine-tune from another run
    ck = torch.load(a.init, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    print(f"fine-tuning from {a.init} (step {ck['step']})", flush=True)
json.dump({**vars(a), "D": lay.D, "params_M": sum(x.numel() for x in model.parameters()) / 1e6}, open(out / "config.json", "w"), indent=1)
print(f"{a.arch} ({a.rep}, D={lay.D}): {sum(x.numel() for x in model.parameters()) / 1e6:.1f} M params | "
      f"train {len(tr)} windows | val {len(va)}", flush=True)
W = {"x0": 1.0, "vel": a.w_vel, "rig": a.w_rig, "dm": a.w_dm, "geo": a.w_geo, "dist": a.w_dist, "pen": a.w_pen,
     "contact": a.w_con, "clear": a.w_clear, "hold_rot": a.w_hold, "hold_pos": a.w_hold, "rest": a.w_rest, "grasp": a.w_grasp}


def to_dev(b):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


FL = full_lay.L
POS3 = [k for k in ("h_root", "r_pos", "o_pos")]          # 3-D positions
POSN = [k for k in ("h_joints", "r_kp")]                   # stacks of 3-D points (ground-truth geometry)
ROT6 = [k for k in ("h_rot", "r_rot", "o_rot")]            # rot6d = [col1, col2] of world rotations


def augment(b):
    """Rigid scene augmentation (training only): yaw about z through the object's start position + a shift, applied to
    human, robot and object together. Interaction (relative poses, contacts, distances) is unchanged; gravity stays z.
    Local quantities (finger pose, robot joints, contact flags, object-frame features) are unaffected; the h_sd / r_sd
    features are used only through their norm. Padded frames are left untouched."""
    x = b["x"] * std_f + mean_f
    B, dv = len(x), x.device
    th = (torch.rand(B, device=dv) * 2 - 1) * math.radians(a.aug_yaw)
    c, s_ = torch.cos(th), torch.sin(th); z, o = torch.zeros_like(th), torch.ones_like(th)
    Rz = torch.stack([c, -s_, z, s_, c, z, z, z, o], -1).reshape(B, 1, 3, 3)
    t = (torch.rand(B, 1, 3, device=dv) * 2 - 1) * a.aug_trans * torch.tensor([1.0, 1.0, 0.5], device=dv)
    ctr = x[:, :1, FL["o_pos"][0]:FL["o_pos"][1]]
    y = x.clone()
    rot = lambda v: torch.einsum("blij,blnj->blni", Rz, v)  # noqa: E731
    for k in POS3 + POSN:
        i0, i1 = FL[k]
        p = x[..., i0:i1].reshape(B, x.shape[1], -1, 3)
        y[..., i0:i1] = (rot(p - ctr[:, :, None]) + ctr[:, :, None] + t[:, :, None]).reshape(B, x.shape[1], -1)
    for k in ROT6:
        i0, i1 = FL[k]
        y[..., i0:i1] = rot(x[..., i0:i1].reshape(B, x.shape[1], 2, 3)).reshape(B, x.shape[1], 6)
    y = torch.where(b["mask"][..., None] > 0, y, x)
    return {**b, "x": (y - mean_f) / std_f}


def losses(net, b, drop):
    xf, m = b["x"], b["mask"]                     # full normalised 303-D ground truth
    x0 = xf[..., cols]
    B = len(x0)
    t = torch.randint(0, diff.T, (B,), device=dev)
    # which agents are given: 0 = none (joint generation), 1 = human + object given, 2 = robot + object given
    if a.stream:  # independent baseline: own stream generated, other agents hidden (zeros = data mean) after frame 0
        km, hide = indep_masks(lay, a.stream, x0.shape, dev, start=bool(a.start))
        x_in = x0 * (1 - hide)
    else:
        r = torch.rand(B, device=dev)
        mode = torch.where(r < a.p_known / 2, 1, torch.where(r < a.p_known, 2, 0))
        km = known_mask(lay, mode, x0.shape, start=bool(a.start))
        x_in = x0
    xt = torch.where(km > 0, x_in, diff.q_sample(x0, t))  # given parts enter clean, as at sampling time
    xh = net(xt, t, {**b, "known_mask": km}, drop=drop, mask=m)
    w = m[..., None] * (1 - km)  # loss only on what had to be generated
    L = {"x0": ((xh - x0) ** 2 * w).sum() / w.sum().clamp(min=1)}
    wv = w[:, 1:] * w[:, :-1]
    L["vel"] = (((xh[:, 1:] - xh[:, :-1]) - (x0[:, 1:] - x0[:, :-1])) ** 2 * wv).sum() / wv.sum().clamp(min=1)
    xc = torch.where(km > 0, x0, xh)              # geometry / physics on the composed state (given parts are exact)
    xd, x0d, xfd = xc * std + mean, x0 * std + mean, xf * std_f + mean_f
    L["rig"] = rigidity_loss(xd, x0d[..., c_idx], m, lay)
    if a.rep == "params":
        w_t = (1 - t.float() / (a.phys_t * diff.T)).clamp(min=0)   # physics only where x0_hat is meaningful
        P, aux = physics.physics_losses(kin, sdf, xd, xfd, b, m, w_t)
        L.update({k: v for k, v in P.items()})
        if a.w_hold or a.w_rest:
            # holding flags: recorded OR the model's own (so contacts it invents are constrained too)
            cflag = torch.maximum(x0d[..., c_idx], (xd[..., c_idx].detach() > 0.5).float())
            L.update(hold_losses(xd, cflag, m, lay, w_t))
        if a.w_grasp:
            L.update(physics.grasp_loss(kin, sdf, xd, x0d, b, x0d[..., c_idx], m, w_t))
    else:
        L["dm"] = distance_map_loss(xd, x0d, m, lay)
    return L


@torch.no_grad()
def validate(net, n_batches=20):
    net.eval(); tot, n = {}, 0
    g = torch.Generator().manual_seed(0)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if dev == "cuda" else None)  # fixed val noise, keep train RNG
    for b in DataLoader(va, batch_size=a.batch, shuffle=True, generator=g, num_workers=2):
        torch.manual_seed(n)
        for k, v in losses(net, to_dev(b), drop=False).items():
            tot[k] = tot.get(k, 0.0) + float(v)
        n += 1
        if n == n_batches:
            break
    net.train()
    torch.set_rng_state(rng[0])
    if rng[1] is not None:
        torch.cuda.set_rng_state_all(rng[1])
    return {k: v / n for k, v in tot.items()}


log = open(out / "log.jsonl", "a"); t0 = time.time(); run, k = {}, 0
model.train()
while step < a.steps:
    for b in dl:
        b = to_dev(b)
        if a.aug_yaw or a.aug_trans:
            b = augment(b)
        drop = torch.rand(len(b["x"]), device=dev) < a.p_uncond
        L = losses(model, b, drop)
        loss = sum(W[n] * v for n, v in L.items() if n in W)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        for n, v in L.items():
            run[n] = run.get(n, 0.0) + float(v)
        k += 1
        if step % a.log_every == 0:
            rec = {"step": step, **{n: round(v / k, 5) for n, v in run.items()}, "loss": round(float(loss), 5),
                   "gnorm": round(float(gn), 3), "sec": round(time.time() - t0)}
            run, k = {}, 0
            if step % a.val_every == 0:
                v, ve = validate(model), validate(ema)
                rec.update({f"val_{n}": round(x, 5) for n, x in v.items()})
                rec.update({f"ema_val_{n}": round(x, 5) for n, x in ve.items()})
                score = ve["x0"] + a.sel_w * (ve.get("contact", 0.0) + ve.get("grasp", 0.0))
                rec["sel_score"] = round(score, 5)
                if a.ema_every and step % a.ema_every == 0:
                    torch.save({"ema": ema.state_dict(), "step": step, "args": vars(a), "val": ve}, out / f"ema_{step}.pt")
                if score < best:
                    best = score
                    torch.save({"ema": ema.state_dict(), "step": step, "args": vars(a), "val": ve}, out / "best.pt")
                    rec["best"] = True
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a),
                  "best": best}
            torch.save(ck, out / "last.tmp"); (out / "last.tmp").rename(out / "last.pt")
            if step % (5 * a.ckpt_every) == 0:
                torch.save({"ema": ema.state_dict(), "step": step, "args": vars(a)}, out / f"ema_{step}.pt")
        if step >= a.steps:
            break
print("done", step, "best ema val x0", best, flush=True)
