"""Figures of the evaluation (runs/eval_report.json from eval_dist.py) and of the Isaac Sim transfer test.

  fig_physics.png    penetration, in-hand spin, untouched-object motion, floating   (small multiples, setups on x)
  fig_handover.png   success, order accuracy, FID, diversity, reaction ADE, nearest-train distance
  fig_isaac.png      Isaac Sim transfer: success rate and object error per source  (if --sim is given)
Recorded data is drawn as a dashed reference line. Colors: fixed categorical order (validated palette), one per model.
usage: python plot_eval.py --report runs/eval_report.json --out viz_out/eval_figs [--sim sim_out/results]
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--report", required=True); ap.add_argument("--out", required=True); ap.add_argument("--sim", default="")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rows = json.load(open(a.report))
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]                     # validated categorical order (light)
SETUPS = [("", "plain"), (" + projection", "+ proj."), (" + guidance", "+ guid."), (" + guidance + projection", "+ guid.\n+ proj.")]
rec = next(r for r in rows if r["model"].startswith("recorded"))
models = []
for r in rows:
    if r["model"].startswith("recorded"):
        continue
    base = r["model"]
    for suf, _ in sorted(SETUPS[1:], key=lambda s: -len(s[0])):          # longest suffix first
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    if base not in models and base in ("DDPM", "FM", "DDPM-hold", "DDPM-hold2"):   # setup-sweep models (baselines in the tables)
        models.append(base)
get = {r["model"]: r for r in rows}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})


def panel(ax, key, title, lower=True, fmt="{:.1f}", label_group=3):
    n, w = len(models), 0.8 / len(models)
    x = np.arange(len(SETUPS))
    for i, m in enumerate(models):
        v = [get.get(m + s, {}).get(key, np.nan) for s, _ in SETUPS]
        bars = ax.bar(x - 0.4 + w * (i + 0.5), v, w * 0.9, color=PAL[i % len(PAL)], label=m, zorder=3,
                      edgecolor=SURF, linewidth=1.0)
        b = bars[label_group]
        if np.isfinite(v[label_group]):
            ax.annotate(fmt.format(v[label_group]), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                        fontsize=7, color=INK2, xytext=(0, 2), textcoords="offset points")
    rv = rec.get(key, np.nan)
    if np.isfinite(rv):
        ax.axhline(rv, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=4)
        ax.annotate(f"recorded {fmt.format(rv)}", (-0.5, rv), ha="left", va="bottom", fontsize=7.5, color=INK2,
                    xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, [s for _, s in SETUPS]); ax.set_title(f"{title}  {'↓' if lower else '↑'}", loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig(specs, fname, suptitle, ncol=3):
    nr = int(np.ceil(len(specs) / ncol))
    f, axs = plt.subplots(nr, ncol, figsize=(4.6 * ncol, 3.2 * nr + 0.7))
    for ax, sp in zip(np.ravel(axs), specs):
        panel(ax, *sp)
    for ax in np.ravel(axs)[len(specs):]:
        ax.axis("off")
    h, l = np.ravel(axs)[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK2, ls=(0, (4, 3)))); l.append("recorded test data")
    f.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 0.985))
    f.suptitle(suptitle, x=0.01, y=0.935, ha="left", fontsize=12, color=INK)
    f.tight_layout(rect=(0, 0, 1, 0.9)); f.savefig(out / fname, dpi=170); plt.close(f)
    print("wrote", out / fname)


fig([("h_pen_p90", "Penetration, human hand (mm)"), ("r_pen_p90", "Penetration, robot hand (mm)"),
     ("float_pct", "Object floating (% of holding phase)"),
     ("h_spin_rate", "Object spin in human hand (°/frame)", True, "{:.2f}"), ("r_spin_rate", "Object spin in robot hand (°/frame)", True, "{:.2f}"),
     ("rest_v", "Untouched object motion (mm/frame)")],
    "fig_physics.png", "Physical plausibility (64 test windows × 2 directions × 4 samples)")
fig([("success", "Hand-over success (%)", False, "{:.0f}"), ("order", "Order accuracy (%)", False, "{:.0f}"),
     ("fid", "FID (motion encoder)", True, "{:.0f}"), ("div_traj", "Diversity: wrist/palm paths (cm)", False, "{:.2f}"),
     ("ade_robot", "Reaction error, robot (cm)", True, "{:.1f}"), ("nn_traj", "Distance to nearest training clip (cm)", False, "{:.1f}")],
    "fig_handover.png", "Hand-over correctness, realism, diversity and novelty")

if a.sim and Path(a.sim).exists():
    R = [json.load(open(p)) for p in sorted(Path(a.sim).glob("*.json"))]
    src = [("rec", "recorded"), ("ddpm", "DDPM"), ("hold", "DDPM-hold")]
    col = {"recorded": INK2, "DDPM": PAL[0], "DDPM-hold": PAL[2]}
    f, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for d_i, d in enumerate(("H->R", "R->H")):
        ax = axs[d_i]
        vals = []
        for k, (pre, lab) in enumerate(src):
            x = [r for r in R if r["clip"].startswith(pre + "__") and r["direction"] == d]
            s = 100 * np.mean([r["success"] for r in x]) if x else np.nan
            vals.append((lab, s, len(x)))
            ax.bar(k, s, 0.6, color=col[lab], zorder=3)
            ax.annotate(f"{s:.0f}% ({sum(r['success'] for r in x)}/{len(x)})", (k, s), ha="center", va="bottom", fontsize=8,
                        color=INK2, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(range(len(src)), [l for _, l in src]); ax.set_ylim(0, 110)
        ax.set_title(f"Isaac Sim transfer success, {d.replace('->', '→')}  ↑", loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    f.suptitle("Object carried by the simulated robot grasp to the end of the clip (+1 s), no drop", x=0.01, ha="left", fontsize=11)
    f.tight_layout(); f.savefig(out / "fig_isaac.png", dpi=170); plt.close(f)
    print("wrote", out / "fig_isaac.png")
