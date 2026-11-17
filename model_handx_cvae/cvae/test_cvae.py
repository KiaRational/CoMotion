"""
test_cvae.py: checks the CVAE on the small FAKE dataset of test_all.py (no real data needed).
    python model/cvae/test_cvae.py          (on a compute node via salloc; ~1-3 min on CPU)
Checks: shapes, frame 0 = start pose, padding ignored, different z -> different motion, bf16 autocast (the GPU
setting) works, a small model learns a toy batch, KL is computed, train_cvae.py runs + resumes, sample_cvae.py writes
the same folders as sample.py. Expect "ALL PASS".
"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))     # model/: data.py, model.py, writer.py, ...
sys.path.insert(0, str(HERE))            # model/cvae/: network.py
from test_all import make_fake_dataset
from data import HandoverClips, COND_KEYS
from network import CVAE, cvae_loss

OK = True


def check(name, cond):
    global OK
    OK &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}", flush=True)


def main(tmp):
    data = tmp / "handover_v3"; make_fake_dataset(data, np.random.default_rng(2))
    ds = HandoverClips(data, "train", train=True)
    batch = [ds[i] for i in range(4)]
    B = {k: torch.stack([torch.as_tensor(b[k]) for b in batch]) for k in ("x", "mask", *COND_KEYS)}
    x, mask, cond = B["x"], B["mask"], {k: B[k] for k in COND_KEYS}
    mask[:, -6:] = 0

    torch.manual_seed(0)
    net = CVAE(dim=64, enc_layers=1, dec_layers=2, heads=4, ff=128, latent=16).eval()
    with torch.no_grad():
        y, mu, lv = net(x, cond, x[:, 0], mask)
        check(f"cvae: output {tuple(y.shape)}, mu {tuple(mu.shape)}, finite",
              y.shape == x.shape and mu.shape == (4, 16) and torch.isfinite(y).all())
        check("cvae: frame 0 = start pose exactly", torch.equal(y[:, 0], x[:, 0]))
        g = torch.Generator().manual_seed(5)
        mu1, _ = net.encode(x, net.groups(cond, x[:, 0]), mask)
        x2 = x.clone(); x2[:, -6:] += 5
        mu2, _ = net.encode(x2, net.groups(cond, x[:, 0]), mask)
        check("cvae: encoder ignores padding frames", (mu1 - mu2).abs().max() < 1e-4)
        s1 = net.sample(cond, x[:, 0], 160, mask, generator=g)
        s2 = net.sample(cond, x[:, 0], 160, mask, generator=g)
        check(f"cvae: two random z give different motions ({(s1 - s2).abs().max():.2e})", (s1 - s2).abs().max() > 1e-4)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            yb, mub, _ = net(x, cond, x[:, 0], mask)
            sb = net.sample(cond, x[:, 0], 160, mask)
        check(f"cvae: bf16 autocast (GPU setting) works, outputs {yb.dtype}",
              yb.dtype == torch.float32 and sb.dtype == torch.float32 and mub.dtype == torch.float32
              and torch.isfinite(yb).all())

    # learns smooth toy motion
    tt = torch.linspace(0, 1, 160)[None, :, None]
    xs = torch.sin(2 * np.pi * (tt * torch.rand(4, 1, 303) * 2 + torch.rand(4, 1, 303)))
    torch.manual_seed(1)
    net = CVAE(dim=64, enc_layers=1, dec_layers=2, heads=4, ff=128, latent=16).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    hist = []
    for _ in range(300):
        loss, parts = cvae_loss(net, xs, cond, mask, beta=1e-4)
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(parts["x0"].item())
    a0, a1 = np.mean(hist[:20]), np.mean(hist[-20:])
    check(f"cvae: learns a toy batch (x0 loss {a0:.3f} -> {a1:.3f}), kl {parts['kl'].item():.2f} finite",
          a1 < 0.6 * a0 and np.isfinite(parts["kl"].item()))

    # scripts end to end
    run, smp = tmp / "run_cvae", tmp / "samples_cvae"
    tiny = ["--dim", "64", "--enc_layers", "1", "--dec_layers", "1", "--heads", "4", "--ff", "128", "--latent", "16",
            "--batch", "4", "--workers", "0", "--val_every", "10", "--val_batches", "2", "--ckpt_every", "10",
            "--log_every", "5", "--warmup", "5", "--kl_warmup", "10"]
    r = subprocess.run([sys.executable, str(HERE / "train.py"), "--data", str(data), "--out", str(run),
                        "--steps", "20", *tiny], capture_output=True, text=True)
    check("cvae/train.py: runs, writes last.pt / best.pt / log.jsonl",
          r.returncode == 0 and all((run / f).exists() for f in ("last.pt", "best.pt", "log.jsonl", "config.json")))
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
    r = subprocess.run([sys.executable, str(HERE / "train.py"), "--data", str(data), "--out", str(run),
                        "--steps", "30", *tiny], capture_output=True, text=True)
    check("cvae/train.py: resumes from step 20", r.returncode == 0 and "resumed from step 20" in r.stdout)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
    r = subprocess.run([sys.executable, str(HERE / "sample.py"), "--ckpt", str(run / "last.pt"), "--data", str(data),
                        "--out", str(smp), "--n", "2", "--k", "2", "--batch", "5"], capture_output=True, text=True)
    folders = sorted(smp.glob("gen/*/*/*/qpos.pt"))
    check(f"cvae/sample.py: writes {len(folders)} gen sample folders (2 dirs x 2 clips x 2 samples)",
          r.returncode == 0 and len(folders) == 8)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
    else:
        d = folders[0].parent
        gt = smp / "gt" / d.relative_to(smp / "gen")
        side = "left" if (d / "left_mano.pt").exists() else "right"
        a_, b_ = torch.load(d / f"{side}_mano.pt"), torch.load(gt / f"{side}_mano.pt")
        check("cvae/sample.py: generated frame 0 matches the real start pose", (a_[0] - b_[0]).abs().max() < 1e-3)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
    print("ALL PASS" if OK else "SOME CHECKS FAILED: send the whole output to Claude")
