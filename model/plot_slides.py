"""Slide figures from runs/eval_report.json (DDPM-grasp left out).
  fig_training_vs_sampling.png  DDPM vs DDPM-hold, without / with guidance + projection, 4 metrics (recorded dashed)
  fig_success.png               success rate per method (ours highlighted, recorded as reference line)
  fig_physics.png               penetration (human / robot) and floating per method
usage: python plot_slides.py --report runs/eval_report.json --out <dir>
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--report", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
R = {r["model"]: r for r in json.load(open(a.report))}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
GP = " + guidance + projection"
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#8a8985", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 14, "figure.dpi": 100})


def bar_labels(ax, bars, fmt):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=11, color=INK)


# ---------------------------------------------------------------- 1. training vs sampling
M = [("h_pen_p90", "Human penetration (mm)", "lower is better", "{:.1f}"),
     ("success", "Hand-over success (%)", "higher is better", "{:.0f}"),
     ("h_spin_rate", "Object spin in the human hand (°/frame)", "lower is better", "{:.2f}"),
     ("rest_v", "Untouched object motion (mm/frame)", "lower is better", "{:.1f}")]
fig, axs = plt.subplots(2, 2, figsize=(12, 8.2))
w = 0.36
for ax, (k, title, note, fmt) in zip(axs.flat, M):
    x = [0, 1]
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], [R["DDPM"][k], R["DDPM" + GP][k]], w, color=BLUE, label="DDPM")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], [R["DDPM-hold"][k], R["DDPM-hold" + GP][k]], w, color=ORANGE,
                label="DDPM-hold (ours)")
    bar_labels(ax, b1, fmt); bar_labels(ax, b2, fmt)
    rec = R["recorded (test)"][k]
    ax.axhline(rec, color=GRAY, ls="--", lw=1.5)
    ax.axhline(rec, color=GRAY, ls="--", lw=1.5, label="recorded data")
    ax.set_xticks(x, ["plain sampling", "+ guidance + projection"])
    ax.set_title(title, loc="left"); ax.text(0, 1.0, note, transform=ax.transAxes, fontsize=10.5, color=INK2, va="bottom")
    ax.set_title(title, loc="left", pad=20)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_ylim(0, max(R["DDPM"][k], R["DDPM" + GP][k], R["DDPM-hold"][k], R["DDPM-hold" + GP][k], rec) * 1.18)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h[:3], l[:3], loc="upper center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Training fixes how the object moves with the hand; guidance + projection fixes the contacts",
             y=0.955, fontsize=14, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(out / "fig_training_vs_sampling.png", dpi=250, facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- 2. success per method
ROWS = [("Independent", "Independent"), ("DDPM", "DDPM"), ("FM", "FM"), ("DDPM-hold", "DDPM-hold (ours)"),
        ("DDPM" + GP, "DDPM + G + P"), ("FM" + GP, "FM + G + P"), ("DDPM-hold" + GP, "DDPM-hold + G + P (ours)")]
fig, ax = plt.subplots(figsize=(10, 5.2))
vals = [R[m]["success"] for m, _ in ROWS][::-1]; labels = [l for _, l in ROWS][::-1]
cols = [ORANGE if "ours" in l else BLUE for l in labels]
bars = ax.barh(range(len(vals)), vals, 0.62, color=cols)
for b, v in zip(bars, vals):
    ax.annotate(f"{v:.0f}%", (v, b.get_y() + b.get_height() / 2), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=12, color=INK)
rec = R["recorded (test)"]["success"]
ax.axvline(rec, color=GRAY, ls="--", lw=1.5)
ax.annotate(f"recorded data {rec:.0f}%", (rec, -0.75), xytext=(-4, 0), textcoords="offset points",
            ha="right", va="center", fontsize=10.5, color=INK2)
ax.set_yticks(range(len(vals)), labels); ax.set_xlim(0, 100); ax.set_xlabel("Hand-over success (%)")
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Hand-over success (higher is better)", loc="left", pad=22)
ax.text(0, 1.01, "correct order, penetration ≤ 5 mm, floating ≤ 10 %, no hand-hand collision", transform=ax.transAxes,
        fontsize=10.5, color=INK2, va="bottom")
ax.set_ylim(-1.1, len(vals) - 0.5)
fig.tight_layout(); fig.savefig(out / "fig_success.png", dpi=250, facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- 3. physics overview
ROWS2 = [("recorded (test)", "Recorded")] + ROWS
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
x = list(range(len(ROWS2))); w = 0.38
hv = [R[m]["h_pen_p90"] for m, _ in ROWS2]; rv = [R[m]["r_pen_p90"] for m, _ in ROWS2]
b1 = axs[0].bar([i - w / 2 - 0.01 for i in x], hv, w, color=BLUE, label="human hand")
b2 = axs[0].bar([i + w / 2 + 0.01 for i in x], rv, w, color=ORANGE, label="robot hand")
bar_labels(axs[0], b1, "{:.1f}"); bar_labels(axs[0], b2, "{:.1f}")
axs[0].set_xticks(x, [l for _, l in ROWS2], fontsize=10.5, rotation=30, ha="right", rotation_mode="anchor")
axs[0].set_ylabel("Penetration into the object (mm, p90)"); axs[0].legend(frameon=False, loc="upper right")
axs[0].set_title("Hand-object penetration (lower is better)", loc="left")
axs[0].yaxis.grid(True, color=GRID, lw=0.8); axs[0].set_axisbelow(True)
fv = [R[m]["float_pct"] for m, _ in ROWS2]
cols = [GRAY] + [ORANGE if "ours" in l else BLUE for _, l in ROWS2[1:]]
bars = axs[1].barh(range(len(fv))[::-1], fv, 0.62, color=cols)
for b, v in zip(bars, fv):
    axs[1].annotate(f"{v:.2f}%", (v, b.get_y() + b.get_height() / 2), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=11, color=INK)
axs[1].set_yticks(range(len(fv))[::-1], [l for _, l in ROWS2], fontsize=10.5); axs[1].set_xscale("symlog", linthresh=0.1)
axs[1].set_xlim(0, 100); axs[1].set_xlabel("Floating object (% of holding frames, log scale)")
axs[1].set_title("Floating object (lower is better)", loc="left")
axs[1].xaxis.grid(True, color=GRID, lw=0.8); axs[1].set_axisbelow(True)
fig.tight_layout(); fig.savefig(out / "fig_physics.png", dpi=250, facecolor="white"); plt.close(fig)
print("saved", sorted(p.name for p in out.glob("fig_*.png")))
