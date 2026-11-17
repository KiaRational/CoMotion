"""
test_all.py: checks the whole pipeline on a small FAKE dataset (no real data needed). Run it once before training.
    python test_all.py                   (on a compute node via salloc; ~2-4 min on CPU)
It checks:
  A. writer: features -> world files reproduce the original motion exactly (round trip, numpy only)
  B. data: the loader reads a v3-style folder, windows contain the handover, padding/mask, directions
  C. model: shapes, padding is ignored, the independent baseline really ignores other agents, the joint one does not,
     a small model learns a toy batch, every sampling option runs
  D. train.py and sample.py run end to end (both modes), resume works, sample folders are written
Expect "ALL PASS". If anything fails, send the whole output to Claude.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OK = True


def check(name, cond):
    global OK
    OK &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}", flush=True)


# ------------------------------------------------------------------ helpers to build fake data (numpy)
def rand_rot(rng, n):
    """n random rotation matrices"""
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def rotvec_to_matrix(v):
    th = np.linalg.norm(v, axis=-1, keepdims=True)[..., None]
    k = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def rot6d(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def fake_clip(rng, T, layout):
    """World-frame tracks of one clip + its canonical features (the same maths as Kiarash's preprocess.py)."""
    from writer import matrix_to_rotvec
    s = lambda k: slice(*layout[k])  # noqa: E731
    RC = rand_rot(rng, 1)[0]; origin = rng.normal(size=3); J0 = rng.normal(size=3) * 0.05
    toC = lambda P: (P - origin) @ RC.T  # noqa: E731
    transl = np.cumsum(rng.normal(size=(T, 3)) * 0.01, 0)
    Rg, Rp, Rr, Ro = rand_rot(rng, T), rand_rot(rng, T * 15).reshape(T, 15, 3, 3), rand_rot(rng, T), rand_rot(rng, T)
    q = np.zeros((T, 30)); q[:, :3] = rng.normal(size=(T, 3)); q[:, 3:6] = matrix_to_rotvec(Rr); q[:, 8:30] = rng.uniform(-1, 1, (T, 22))
    opos = rng.normal(size=(T, 3))
    f = np.zeros((T, 303))
    f[:, s("h_root")] = toC(transl + J0)
    f[:, s("h_rot")] = rot6d(RC @ Rg)
    f[:, s("h_pose")] = rot6d(Rp).reshape(T, 90)
    f[:, s("h_joints")] = rng.normal(size=(T, 63)) * 0.1
    f[:, s("r_pos")] = toC(q[:, :3]); f[:, s("r_rot")] = rot6d(RC @ Rr); f[:, s("r_joints")] = q[:, 8:30]
    f[:, s("o_pos")] = toC(opos); f[:, s("o_rot")] = rot6d(RC @ Ro)
    f[:, 202:301] = rng.normal(size=(T, 99)) * 0.05
    f[:, 301:303] = rng.integers(0, 2, (T, 2))
    world = {"transl": transl, "Rg": Rg, "Rp": Rp, "q": q, "Rr": Rr, "opos": opos, "Ro": Ro}
    meta = {"R_world_to_C": RC.tolist(), "origin": origin.tolist(), "mano_J0": J0.tolist()}
    return f.astype(np.float32), world, meta


def make_fake_dataset(root, rng):
    from layout import DEFAULT_LAYOUT
    root.mkdir(parents=True, exist_ok=True)
    objects = ["box", "sprite", "duck_toy"]
    stats = []
    for split, n in (("train", 24), ("val", 8), ("test", 4)):
        feats, metas, fields = [], [], {k: [] for k in ("direction", "side", "obj_id", "betas", "grasp", "h_on", "release", "quality", "seq", "src_seq")}
        for i in range(n):
            T = int(rng.integers(60, 220)); f, _, m = fake_clip(rng, T, DEFAULT_LAYOUT)
            g = int(0.86 * T); rel = min(T - 1, g + 5); side = ["right", "left"][i % 2]; d = i % 2
            seq = f"{i % 5}/{objects[i % 3]}/{i}"
            feats.append(f)
            for k, v in (("direction", d), ("side", int(side == "left")), ("obj_id", i % 3), ("betas", rng.normal(size=10)),
                         ("grasp", g), ("h_on", 8), ("release", rel), ("quality", ["GOOD", "FIXABLE", "BAD"][i % 3 if i > 2 else 0]),
                         ("seq", seq), ("src_seq", seq)):
                fields[k].append(v)
            metas.append({**m, "seq": seq, "side": side, "betas": fields["betas"][-1].tolist(), "T": T, "grasp": g})
        lens = [len(f) for f in feats]
        np.savez(root / f"{split}.npz", feats=np.concatenate(feats), offsets=np.r_[0, np.cumsum(lens)],
                 **{k: np.array(v) for k, v in fields.items()})
        json.dump(metas, open(root / f"{split}_meta.json", "w"))
        if split == "train":
            stats = np.concatenate(feats)
    mean, std = stats.mean(0), np.maximum(stats.std(0), 1e-3)
    mean[301:], std[301:] = 0, 1
    np.savez(root / "norm.npz", mean=mean, std=std)
    np.savez(root / "objects.npz", names=np.array(objects), points=rng.normal(size=(3, 1024, 3)) * 0.05,
             normals=rng.normal(size=(3, 1024, 3)), bps=rng.uniform(0, 0.1, (3, 1024)), radius=np.array([0.05, 0.1, 0.08]))
    json.dump({"D": 303, "layout": DEFAULT_LAYOUT, "fps": 15, "objects": objects}, open(root / "meta.json", "w"))


# ================================================================== A. writer round trip (numpy only)
def test_writer():
    from writer import to_world, rot6d_to_matrix, matrix_to_rotvec
    from layout import DEFAULT_LAYOUT
    rng = np.random.default_rng(0)
    R = rand_rot(rng, 2000)
    R[:3] = [np.eye(3), np.diag([1.0, -1, -1]), np.diag([-1.0, 1, -1])]          # edge cases: 0 and 180 degrees
    check("rotation: 6D -> matrix -> axis-angle -> matrix is exact",
          np.abs(rotvec_to_matrix(matrix_to_rotvec(rot6d_to_matrix(rot6d(R)))) - R).max() < 1e-6)
    f, w, m = fake_clip(rng, 50, DEFAULT_LAYOUT)
    out = to_world(f.astype(np.float64), {**m, "betas": [0.0] * 10, "side": "right"}, DEFAULT_LAYOUT)
    mano, q, op = out["right_mano.pt"], out["qpos.pt"], out["obj_pose.pt"]
    err = max(np.abs(mano[:, :3] - w["transl"]).max(), np.abs(rotvec_to_matrix(mano[:, 3:6]) - w["Rg"]).max(),
              np.abs(rotvec_to_matrix(mano[:, 6:51].reshape(50, 15, 3)) - w["Rp"]).max(),
              np.abs(q[:, :3] - w["q"][:, :3]).max(), np.abs(rotvec_to_matrix(q[:, 3:6]) - w["Rr"]).max(),
              np.abs(q[:, 8:] - w["q"][:, 8:]).max(), np.abs(op[:, :3, 3] - w["opos"]).max(), np.abs(op[:, :3, :3] - w["Ro"]).max())
    check(f"writer: features -> world reproduces human, robot, object (max error {err:.1e}; float32 features)", err < 1e-4)


def test_window():
    from data import window_start
    rng = np.random.default_rng(1)
    ok = True
    for _ in range(2000):
        T = int(rng.integers(20, 320)); g = int(rng.integers(0, T)); rel = int(min(T, g + rng.integers(1, 30)))
        for train in (True, False):
            s = window_start(T, g, rel, 160, train, np.random)
            ok &= 0 <= s <= max(0, T - 160)
            if T > 160 and rel + 5 - (g - 10) <= 160 and g >= 10:
                ok &= s <= g - 10 and s + 160 >= min(T, rel + 5)
    check("data: windows stay inside the clip and contain grasp-10 .. release+5", ok)


# ================================================================== B-D need PyTorch
def test_torch(tmp):
    import torch
    from data import HandoverClips, COND_KEYS
    from model import Denoiser as HandXDenoiser
    from layout import agent_columns, DEFAULT_LAYOUT
    from diffusion import Diffusion, start_gamma, agent_gamma
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = tmp / "handover_v3"; make_fake_dataset(data, np.random.default_rng(2))

    # ---- B. data
    ds = HandoverClips(data, "train", train=True)
    it = ds[0]
    check(f"data: {len(ds)} usable train clips (BAD skipped), x {tuple(it['x'].shape)}, mask sums to the real frames",
          len(ds) < 24 and it["x"].shape == (160, 303) and 0 < it["mask"].sum() <= 160)
    check("data: both directions present", set(ds.direction[ds.clips].tolist()) == {0, 1})
    check("data: H->R-only filter works", set(HandoverClips(data, "train", directions=(0,)).direction[
        HandoverClips(data, "train", directions=(0,)).clips].tolist()) == {0})

    # ---- C. model
    g = agent_columns(DEFAULT_LAYOUT)
    check(f"model: agents human {len(g[0])}, robot {len(g[1])}, object {len(g[2])} cover all 303 columns once",
          sorted(sum(g, [])) == list(range(303)))
    batch = [ds[i] for i in range(4)]
    B = {k: torch.stack([torch.as_tensor(b[k]) for b in batch]).to(dev) for k in ("x", "mask", *COND_KEYS)}
    x, mask, cond = B["x"], B["mask"], {k: B[k] for k in COND_KEYS}
    mask[:, -6:] = 0                                                   # make sure some padding exists
    t = torch.randint(0, 400, (4,), device=dev)
    for indep in (False, True):
        name = "independent" if indep else "joint"
        net = HandXDenoiser(independent=indep, dim=128, layers=2, heads=4, ff=256).to(dev).eval()
        with torch.no_grad():
            y = net(x, t, cond, start=x[:, 0], mask=mask)
            check(f"model {name}: output shape and finite", y.shape == x.shape and torch.isfinite(y).all())
            x2 = x.clone(); x2[:, -6:] += 5
            check(f"model {name}: padding frames are ignored",
                  (net(x2, t, cond, start=x[:, 0], mask=mask) - y)[:, :-6].abs().max() < 1e-4)
            x3 = x.clone(); x3[:, :, g[1]] += torch.randn_like(x3[:, :, g[1]])
            y3 = net(x3, t, cond, start=x3[:, 0], mask=mask)
            dh, do = (y3 - y)[:, :, g[0]].abs().max().item(), (y3 - y)[:, :, g[2]].abs().max().item()
            if indep:
                check(f"model independent: human and object ignore the robot ({dh:.1e}, {do:.1e})", dh < 1e-4 and do < 1e-4)
            else:
                check(f"model joint: the human reacts to the robot ({dh:.1e})", dh > 1e-3)
    diff = Diffusion(T=50)
    # smooth toy motion (random slow sine waves per column), so a tiny model has something learnable
    tt = torch.linspace(0, 1, 160, device=dev)[None, :, None]
    xs = torch.sin(2 * np.pi * (tt * torch.rand(4, 1, 303, device=dev) * 2 + torch.rand(4, 1, 303, device=dev)))
    for indep in (False, True):
        name = "independent" if indep else "joint"
        torch.manual_seed(1)
        net = HandXDenoiser(independent=indep, dim=128, layers=2, heads=4, ff=256).to(dev).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        hist = []
        for _ in range(300):
            loss, parts = diff.loss(net, xs, cond, mask)
            opt.zero_grad(); loss.backward(); opt.step(); hist.append(parts["x0"].item())
        a0, a1 = np.mean(hist[:20]), np.mean(hist[-20:])
        check(f"model {name}: learns a toy batch (x0 loss {a0:.3f} -> {a1:.3f})", a1 < 0.6 * a0)
        net.eval()
        s = diff.sample(net, cond, x[:, 0], x.shape, mask=mask, known=x, gamma=start_gamma(x.shape, dev))
        check(f"model {name}: sampling works, frame 0 = start pose", torch.isfinite(s).all() and torch.allclose(s[:, 0], x[:, 0]))
        s = diff.sample(net, cond, x[:, 0], x.shape, mask=mask, cfg=2.0, sampler="renoise", known=x,
                        gamma=agent_gamma(x.shape, g[0], dev))
        check(f"model {name}: CFG + given-agent + renoise sampler run", torch.isfinite(s).all())

    # ---- D. scripts end to end
    tiny = ["--dim", "64", "--layers", "1", "--heads", "4", "--ff", "128", "--T", "20", "--batch", "4", "--workers", "0",
            "--val_every", "10", "--val_batches", "2", "--ckpt_every", "10", "--log_every", "5", "--warmup", "5"]
    for mode in ("joint", "independent"):
        run = tmp / f"run_{mode}"
        r = subprocess.run([sys.executable, str(HERE / "train.py"), "--data", str(data), "--out", str(run), "--mode", mode,
                            "--steps", "20", *tiny], capture_output=True, text=True)
        check(f"train.py {mode}: runs, writes last.pt / best.pt / log.jsonl",
              r.returncode == 0 and all((run / f).exists() for f in ("last.pt", "best.pt", "log.jsonl", "config.json")))
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-3000:])
        r = subprocess.run([sys.executable, str(HERE / "train.py"), "--data", str(data), "--out", str(run), "--mode", mode,
                            "--steps", "30", *tiny], capture_output=True, text=True)
        check(f"train.py {mode}: resumes from step 20", r.returncode == 0 and "resumed from step 20" in r.stdout)
        smp = tmp / f"samples_{mode}"
        r = subprocess.run([sys.executable, str(HERE / "sample.py"), "--ckpt", str(run / "best.pt"), "--data", str(data),
                            "--out", str(smp), "--n", "2", "--k", "2", "--tasks", "gt,gen,robot,human", "--batch", "5"],
                           capture_output=True, text=True)
        folders = sorted(smp.glob("gen/*/*/*/qpos.pt"))
        check(f"sample.py {mode}: writes {len(folders)} gen sample folders (2 dirs x 2 clips x 2 samples)",
              r.returncode == 0 and len(folders) == 8)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-3000:])
        else:
            d = folders[0].parent
            gt = smp / "gt" / d.relative_to(smp / "gen")
            side = "left" if (d / "left_mano.pt").exists() else "right"
            a_, b_ = torch.load(d / f"{side}_mano.pt"), torch.load(gt / f"{side}_mano.pt")
            check(f"sample.py {mode}: generated frame 0 matches the real start pose", (a_[0] - b_[0]).abs().max() < 1e-3)
            rb = sorted(smp.glob("robot/*/*/*"))[0]
            gt2 = smp / "gt" / rb.relative_to(smp / "robot")
            same = (torch.load(rb / f"{side}_mano.pt") - torch.load(gt2 / f"{side}_mano.pt")).abs().max() if (rb / f"{side}_mano.pt").exists() else torch.tensor(0.)
            check(f"sample.py {mode}: task 'robot' keeps the given human exactly", same < 1e-3)


if __name__ == "__main__":
    test_writer()
    test_window()
    try:
        import torch  # noqa: F401
        with tempfile.TemporaryDirectory() as d:
            test_torch(Path(d))
    except ImportError:
        print("PyTorch not installed: skipped parts B-D (activate ~/venvs/handx)")
        OK = False
    print("ALL PASS" if OK else "SOME CHECKS FAILED: send the whole output to Claude")
