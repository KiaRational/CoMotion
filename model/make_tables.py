"""Two result tables from runs/eval_report.json (eval_dist.py) and the Isaac Sim transfer results.

  table_baseline.{md,tex}   recorded data, baselines and ours (DDPM-hold + guidance + projection), key metrics
  table_full.{md,tex}       every model x setup, every metric (three blocks: physics / contact + hand-over / distribution)
Best value per column (excluding the recorded data) in bold; arrows give the better direction.
usage: python make_tables.py --report runs/eval_report.json --sim sim_out/results --out viz_out/eval_figs
"""
import argparse, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--report", required=True); ap.add_argument("--sim", default=""); ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = {r["model"]: r for r in json.load(open(a.report))}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

# Isaac Sim transfer (H->R; R->H is reported separately: the recorded role-swap grasps fail too)
SIM = {}
if a.sim and Path(a.sim).exists():
    R = [json.load(open(p)) for p in Path(a.sim).glob("*.json")]
    for pre, model in (("rec", "recorded (test)"), ("ddpm", "DDPM + guidance + projection"), ("hold", "DDPM-hold + guidance + projection")):
        for d, k in (("H->R", "isaac_h2r"), ("R->H", "isaac_r2h")):
            x = [r["success"] for r in R if r["clip"].startswith(pre + "__") and r["direction"] == d]
            if x:
                rows.setdefault(model, {"model": model})[k] = 100 * np.mean(x)
                rows[model][k + "_n"] = f"{sum(x)}/{len(x)}"

# (key, header, lower-is-better (None = no 'best'), decimals)
M = {
    "h_pen_p90": ("Pen. H (mm)", True, 2), "r_pen_p90": ("Pen. R (mm)", True, 2),
    "float_pct": ("Float (%)", True, 1), "h_spin_rate": ("Spin H (°/fr)", True, 2), "r_spin_rate": ("Spin R (°/fr)", True, 2),
    "rest_v": ("Untouched motion (mm/fr)", True, 2), "clear_frames": ("Clear. viol. (fr)", True, 2),
    "h_drift": ("Drift H (cm)", True, 2), "r_drift": ("Drift R (cm)", True, 2), "h_spin": ("Spin H total (°)", True, 1),
    "r_spin": ("Spin R total (°)", True, 1),
    "h_cratio": ("Contact ratio H", False, 3), "r_cratio": ("Contact ratio R", False, 3),
    "h_ciou": ("Contact IoU H", False, 2), "r_ciou": ("Contact IoU R", False, 2),
    "ho_dist_err": ("Hand-over dist. err (cm)", True, 2), "order": ("Order acc. (%)", False, 0), "success": ("Success (%)", False, 0),
    "isaac_h2r": ("Isaac transfer H→R (%)", False, 0), "isaac_r2h": ("Isaac transfer R→H (%)", False, 0),
    "fid": ("FID", True, 0), "div_traj": ("Diversity (cm)", False, 2), "div_time": ("Diversity timing (fr)", False, 1),
    "div_emb": ("Diversity emb.", False, 2), "ade_robot": ("Reaction ADE R (cm)", True, 2), "ade_human": ("Reaction ADE H (cm)", True, 2),
    "nn_traj": ("Nearest train (cm)", None, 1), "nn_emb": ("Nearest train emb.", None, 1),
}


def fmt(r, k, best):
    v = r.get(k, np.nan)
    if v is None or not np.isfinite(v):
        return "–", "–"
    s = f"{v:.{M[k][2]}f}"
    if k.startswith("isaac") and r.get(k + "_n"):
        s += f" ({r[k + '_n']})"
    b = best.get(k) is not None and abs(v - best[k]) < 1e-9
    return (f"**{s}**" if b else s), (f"\\textbf{{{s}}}" if b else s)


def table(names, keys, title):
    best = {}
    for k in keys:
        lo = M[k][1]
        vals = [rows[n].get(k, np.nan) for n in names if n in rows and not n.startswith("recorded")]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        if vals and lo is not None:
            best[k] = min(vals) if lo else max(vals)
    arrow = lambda k: "" if M[k][1] is None else (" ↓" if M[k][1] else " ↑")  # noqa: E731
    md = [f"**{title}**", "", "| Method | " + " | ".join(M[k][0] + arrow(k) for k in keys) + " |", "|---|" + "---|" * len(keys)]
    tx = ["\\begin{tabular}{l" + "c" * len(keys) + "}", "\\toprule",
          "Method & " + " & ".join(M[k][0].replace("%", "\\%").replace("°", "$^\\circ$") +
                                   ("" if M[k][1] is None else (" $\\downarrow$" if M[k][1] else " $\\uparrow$")) for k in keys) + " \\\\", "\\midrule"]
    for n in names:
        if n not in rows:
            continue
        cells = [fmt(rows[n], k, {} if n.startswith("recorded") else best) for k in keys]
        label = n.replace("recorded (test)", "Recorded (test)")
        md.append(f"| {label} | " + " | ".join(c[0] for c in cells) + " |")
        tx.append(label.replace("_", "\\_") + " & " + " & ".join(c[1].replace("%", "\\%") for c in cells) + " \\\\")
        if n.startswith("recorded"):
            tx.append("\\midrule")
    tx += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(md), "\n".join(tx)


# ------------------------------------------------------------------ baseline table
BASE = ["recorded (test)", "Independent", "DDPM", "FM", "DDPM + projection", "FM + guidance + projection",
        "DDPM + guidance + projection", "DDPM-hold + guidance + projection"]
BK = ["h_pen_p90", "r_pen_p90", "float_pct", "h_spin_rate", "r_spin_rate", "rest_v", "order", "success", "isaac_h2r",
      "fid", "div_traj", "ade_robot", "nn_traj"]
md, tx = table(BASE, BK, "Baselines vs ours (DDPM-hold + guidance + projection) — 64 test windows × 2 directions × 4 samples")
note = ("\n\nIndependent = one model per agent (human / robot / object), each sees only the start pose. "
        "DDPM + projection = PhysDiff-style physics projection on the last 4 denoising steps. "
        "Isaac transfer = after the scripted human lets go, the simulated Shadow grasp carries the object to the end (+1 s) "
        "without dropping it (6 windows; R→H fails for the recorded role-swap data as well, see the full table). "
        "Spin / untouched motion: recorded data contain tracking noise, lower than recorded is better. "
        "FID uses a motion encoder trained to recognise objects + hand-over phases; the Independent baseline scoring best shows it "
        "is not sensitive to interaction quality, so read FID as single-agent motion realism only.")
(out / "table_baseline.md").write_text(md + note + "\n"); (out / "table_baseline.tex").write_text(tx + "\n")

# ------------------------------------------------------------------ full table
FULL = ["recorded (test)", "Independent"]
for m in ("DDPM", "FM", "DDPM-hold", "DDPM-hold2"):
    FULL += [m, f"{m} + projection", f"{m} + guidance", f"{m} + guidance + projection"]
blocks = [("A. Physical plausibility", ["h_pen_p90", "r_pen_p90", "float_pct", "clear_frames", "h_spin_rate", "r_spin_rate",
                                        "h_spin", "r_spin", "h_drift", "r_drift", "rest_v"]),
          ("B. Contact and hand-over", ["h_cratio", "r_cratio", "h_ciou", "r_ciou", "ho_dist_err", "order", "success",
                                       "isaac_h2r", "isaac_r2h"]),
          ("C. Realism, reaction, diversity, novelty", ["fid", "ade_robot", "ade_human", "div_traj", "div_time", "div_emb",
                                                        "nn_traj", "nn_emb"])]
mds, txs = [], []
for t, ks in blocks:
    m_, t_ = table(FULL, ks, t)
    mds.append(m_); txs.append(f"% {t}\n" + t_)
(out / "table_full.md").write_text("\n\n".join(mds) + "\n"); (out / "table_full.tex").write_text("\n\n".join(txs) + "\n")
print((out / "table_baseline.md").read_text())
print((out / "table_full.md").read_text())
