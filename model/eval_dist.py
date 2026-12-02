"""Distribution-level metrics + the final evaluation report.

  FID        Frechet distance between motion embeddings of generated and recorded windows. The embedding network
             (motion encoder, transformer on the 141-D parameter state, trained here to recognise the object from the
             motion of all three agents) is fitted on the TRAIN split; reference statistics = train windows.
  diversity  per test window, K samples from the same start pose: mean pairwise distance of the wrist and palm
             trajectories (cm), std of the hand-over frame (frames, from evaluate.py), mean pairwise embedding distance
  novelty    distance of each generated window to its nearest TRAIN window: wrist + palm + object trajectories
             (resampled to 64 frames, cm) and in embedding space
  reaction   ADE (cm) of the generated agent when the other agent + object are given (robot mode: palm, human: wrist)
Also merges the per-sequence physics metrics of evaluate.py (<setup>/eval_joint.jsonl) into one markdown table.
usage: python eval_dist.py --data <data_dir> --runs <P>/runs --models cond12_v3:DDPM,... --gt <gt dir> --out report.md
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy import linalg

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "preprocess" / "07_build_dataset")]
from dataset import HandoverDataset  # noqa: E402
from features import Layout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--models", required=True)
ap.add_argument("--gt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--setups", default="plain:plain,proj:+ projection,guide:+ guidance,gp:+ guidance + projection")
ap.add_argument("--enc", default="", help="encoder checkpoint (trained and saved here if missing)")
ap.add_argument("--steps", type=int, default=4000)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
lay = Layout(a.data).L
rng = lambda k: list(range(*lay[k]))  # noqa: E731
COLS = rng("h_root") + rng("h_rot") + rng("h_pose") + rng("r_pos") + rng("r_rot") + rng("r_joints") + rng("o_pos") + rng("o_rot") + rng("contact")
POS = [rng("h_root"), rng("r_pos"), rng("o_pos")]
norm = np.load(Path(a.data) / "norm.npz"); MEAN, STD = norm["mean"][COLS], norm["std"][COLS]
Lmax = 160

# ------------------------------------------------------------------ data
tr = HandoverDataset(a.data, "train", L=Lmax, reverse="none", train=False, normalise=False)
train_w = []
for j in range(len(tr)):
    it = tr[j]; n = int(it["mask"].sum())
    train_w.append((it["x"][:n].numpy(), int(it["obj_id"])))
n_obj = max(o for _, o in train_w) + 1
print(f"train windows {len(train_w)}, objects {n_obj}", flush=True)


def pad(fs):
    X = np.zeros((len(fs), Lmax, len(COLS)), np.float32); M = np.zeros((len(fs), Lmax), np.float32)
    for i, f in enumerate(fs):
        n = min(len(f), Lmax); X[i, :n] = (f[:n, COLS] - MEAN) / STD; M[i, :n] = 1
    return torch.tensor(X), torch.tensor(M)


def traj(f, n=64):
    """wrist, palm, object positions resampled to n frames -> [n, 9] (m)"""
    p = np.concatenate([f[:, c] for c in POS], 1)
    t = np.linspace(0, len(p) - 1, n)
    return np.stack([np.interp(t, np.arange(len(p)), p[:, d]) for d in range(p.shape[1])], 1)


# ------------------------------------------------------------------ motion encoder
class Enc(nn.Module):
    """transformer over the 141-D parameter state; heads: object class (pooled) + hand-over phase per frame"""
    def __init__(self, d_in, n_cls, d=256):
        super().__init__()
        self.inp = nn.Linear(d_in, d); self.pos = nn.Parameter(torch.randn(1, Lmax, d) * 0.02)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.2, batch_first=True, norm_first=True), 4)
        self.out = nn.Linear(d, n_cls); self.ph = nn.Linear(d, 4)

    def tokens(self, x, m):
        return self.tf(self.inp(x) + self.pos[:, :x.shape[1]], src_key_padding_mask=m == 0)

    def embed(self, x, m):
        h = self.tokens(x, m)
        return (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)

    def forward(self, x, m):
        h = self.tokens(x, m)
        return self.out((h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)), self.ph(h)


enc_path = Path(a.enc or Path(a.runs) / "eval_encoder.pt")
enc = Enc(len(COLS), n_obj).to(dev)
if enc_path.exists():
    enc.load_state_dict(torch.load(enc_path, map_location=dev))
else:
    # random crops of the train clips (as in diffusion training), 10 % of the clips held out to check generalisation
    trr = HandoverDataset(a.data, "train", L=Lmax, reverse="none", train=True, normalise=False)
    perm = np.random.permutation(len(trr)); nv = len(trr) // 10; vi, ti = perm[:nv], perm[nv:]

    def batch(ix):
        its = [trr[int(j)] for j in ix]
        X, M = pad([it["x"][:int(it["mask"].sum())].numpy() for it in its])
        return X.to(dev), M.to(dev), torch.stack([it["obj_id"] for it in its]).to(dev), torch.stack([it["phase"] for it in its]).to(dev)
    Xv, Mv, Yv, Pv = batch(vi)
    opt = torch.optim.AdamW(enc.parameters(), 3e-4, weight_decay=5e-2)
    for step in range(a.steps):
        x, m, y, ph = batch(np.random.choice(ti, 128))
        x = x + 0.02 * torch.randn_like(x)                                      # light noise: robust to sample noise
        lo, lp = enc(x, m)
        loss = nn.functional.cross_entropy(lo, y) + nn.functional.cross_entropy(lp.flatten(0, 1), ph.flatten(), ignore_index=-1)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 1000 == 0:
            enc.eval()
            with torch.no_grad():
                lo, lp = enc(Xv, Mv); ok = Pv >= 0
                acc, pacc = (lo.argmax(-1) == Yv).float().mean(), (lp.argmax(-1) == Pv)[ok].float().mean()
            enc.train(); print(f"encoder step {step + 1} loss {loss.item():.3f} | held-out clips: object acc {acc:.3f}, phase acc {pacc:.3f}", flush=True)
    torch.save(enc.state_dict(), enc_path)
enc.eval()


@torch.no_grad()
def embed(fs):
    X, M = pad(fs); out = []
    for i in range(0, len(X), 256):
        out.append(enc.embed(X[i:i + 256].to(dev), M[i:i + 256].to(dev)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def fid(e1, e2):
    m1, m2 = e1.mean(0), e2.mean(0); s1, s2 = np.cov(e1, rowvar=False), np.cov(e2, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


E_tr = embed([f for f, _ in train_w])
T_tr = torch.tensor(np.stack([traj(f).reshape(-1) for f, _ in train_w]))


def nn_dist(fs, E):
    """nearest train window: trajectory distance (mean over 64 frames x 3 agents, cm) and embedding distance"""
    Tq = torch.tensor(np.stack([traj(f).reshape(-1) for f in fs]))
    dt = torch.cdist(Tq.view(len(fs), 64 * 3, 3).transpose(0, 1).double(), T_tr.view(len(T_tr), 64 * 3, 3).transpose(0, 1).double())
    d_tr = dt.mean(0).min(1).values.numpy() * 100                          # mean point distance, cm
    d_e = torch.cdist(torch.tensor(E), torch.tensor(E_tr)).min(1).values.numpy()
    return d_tr, d_e


def read_dir(d):
    """{seq name: features} for every window under a mode dir"""
    return {"/".join(p.parent.parts[-3:]): np.load(p) for p in sorted(Path(d).glob("*/*/*/features.npy"))}


def group(name):
    s, o, n = name.split("/")
    return f"{s}/{o}/{'_'.join(n.split('_')[:2])}"


gt = read_dir(a.gt)
gt_by = {group(k): v for k, v in gt.items()}
E_gt = embed(list(gt.values()))
rows = []


def summarise(label, d, react=None):
    r = {"model": label}
    jf = Path(d).parent / "eval_joint.jsonl" if Path(d).name == "joint" else Path(d).parent / "eval_gt.jsonl"
    G = [json.loads(l) for l in open(jf)] if jf.exists() else []
    G = [g for g in G if "error" not in g]
    med = lambda k: float(np.nanmedian([g.get(k, np.nan) for g in G])) if G else np.nan  # noqa: E731
    pct = lambda k: float(np.nanmean([g.get(k, np.nan) for g in G]) * 100) if G else np.nan  # noqa: E731
    r.update({k: med(k) for k in ("h_pen_p90", "r_pen_p90", "h_drift", "r_drift", "h_spin", "r_spin", "h_spin_rate", "r_spin_rate", "ho_dist_err", "rest_v")})
    r.update({k: float(np.nanmean([g.get(k, np.nan) for g in G])) if G else np.nan
              for k in ("h_cratio", "r_cratio", "h_ciou", "r_ciou", "float_pct", "clear_frames")})
    r["order"], r["success"], r["n"] = pct("order_ok"), pct("success"), len(G)
    F = read_dir(d)
    names = list(F)
    E = embed([F[k] for k in names])
    # FID on equal-size sets (one sample per window, as many windows as the recorded test set), averaged over sample index
    sub = defaultdict(list)
    for i, k in enumerate(names):
        sub[k.rsplit("_", 1)[1]].append(i)
    r["fid"] = float(np.mean([fid(E[ix], E_tr) for ix in sub.values()]))
    dtr, de = nn_dist([F[k] for k in names], E)
    r["nn_traj"], r["nn_emb"] = float(np.median(dtr)), float(np.median(de))
    # diversity over the K samples of each window
    grp = defaultdict(list)
    for i, k in enumerate(names):
        grp[group(k)].append(i)
    tb = defaultdict(list)
    for g in G:
        tb[group(g["seq"])].append(g["t_both"] if g["t_both"] >= 0 else np.nan)
    sd_t, sd_e, sd_tm = [], [], []
    for gk, ix in grp.items():
        if len(ix) < 2:
            continue
        P = [np.concatenate([F[names[i]][:, c] for c in POS[:2]], 1) for i in ix]
        n = min(len(p) for p in P)
        pw = [np.linalg.norm((P[i][:n] - P[j][:n]).reshape(n, 2, 3), axis=-1).mean() * 100 for i in range(len(P)) for j in range(i + 1, len(P))]
        sd_t.append(np.mean(pw))
        sd_e.append(np.mean([np.linalg.norm(E[i] - E[j]) for i in ix for j in ix if i < j]))
        if len(tb[gk]) >= 2:
            sd_tm.append(np.nanstd(tb[gk]))
    r["div_traj"] = float(np.mean(sd_t)) if sd_t else np.nan
    r["div_time"] = float(np.nanmean(sd_tm)) if sd_tm else np.nan
    r["div_emb"] = float(np.mean(sd_e)) if sd_e else np.nan
    # reaction ADE
    for mode, key in (("robot", "r_pos"), ("human", "h_root")):
        rd = Path(d).parent / mode
        if react is False or not rd.exists():
            r[f"ade_{mode}"] = np.nan; continue
        R = read_dir(rd); c = rng(key); err = []
        for k, f in R.items():
            g = gt_by.get(group(k))
            if g is not None:
                n = min(len(f), len(g)); err.append(np.linalg.norm(f[1:n, c] - g[1:n, c], axis=1).mean() * 100)
        r[f"ade_{mode}"] = float(np.mean(err)) if err else np.nan
    print(label, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return r


rows.append(summarise("recorded (test)", a.gt, react=False))
setups = [s.split(":") for s in a.setups.split(",")]
for spec in a.models.split(","):
    run, name = spec.split(":")
    for tag, sl in setups:
        d = Path(a.runs) / run / f"ev_{tag}" / "joint"
        if d.exists():
            rows.append(summarise(f"{name} {sl}" if tag != "plain" else name, d))

COLS_OUT = [
    ("h_pen_p90", "Pen. human (mm) ↓", 2), ("r_pen_p90", "Pen. robot (mm) ↓", 2),
    ("h_cratio", "Contact ratio human ↑", 3), ("r_cratio", "Contact ratio robot ↑", 3),
    ("h_ciou", "Contact IoU human ↑", 2), ("r_ciou", "Contact IoU robot ↑", 2),
    ("h_drift", "Drift in human hand (cm) ↓", 2), ("r_drift", "Drift in robot hand (cm) ↓", 2),
    ("h_spin", "Spin in human hand (°) ↓", 1), ("r_spin", "Spin in robot hand (°) ↓", 1),
    ("h_spin_rate", "Spin rate human hand (°/frame) ↓", 2), ("r_spin_rate", "Spin rate robot hand (°/frame) ↓", 2),
    ("ho_dist_err", "Handover dist. err (cm) ↓", 2),
    ("ade_robot", "Reaction ADE robot (cm) ↓", 2), ("ade_human", "Reaction ADE human (cm) ↓", 2),
    ("div_traj", "Diversity traj. (cm) ↑", 2), ("div_time", "Diversity timing (frames) ↑", 1), ("div_emb", "Diversity emb. ↑", 2),
    ("fid", "FID ↓", 2), ("float_pct", "Floating (%) ↓", 1), ("rest_v", "Untouched obj. motion (mm/frame) ↓", 2),
    ("clear_frames", "Clearance violations (frames) ↓", 2), ("order", "Order acc. (%) ↑", 0), ("success", "Success (%) ↑", 0),
    ("nn_traj", "Nearest train traj. (cm) ↑", 2), ("nn_emb", "Nearest train emb. ↑", 2)]
with open(a.out, "w") as fo:
    fo.write("| metric | " + " | ".join(r["model"] for r in rows) + " |\n|---|" + "---|" * len(rows) + "\n")
    for k, lab, nd in COLS_OUT:
        fo.write(f"| {lab} | " + " | ".join("–" if not np.isfinite(r.get(k, np.nan)) else f"{r[k]:.{nd}f}" for r in rows) + " |\n")
    fo.write("| n sequences | " + " | ".join(str(r["n"]) for r in rows) + " |\n")
json.dump(rows, open(Path(a.out).with_suffix(".json"), "w"), indent=1)
print(open(a.out).read())
