"""Paper figures (AAAI sizes): qualitative grid from rendered frames + column-width results plot.
usage: python make_figs.py <window> [<window> ...]   (cwd = report/)  -> figures/qual_<window>.png, figures/results.png"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FD = "/scratch/kghasemz/PCGML/renders/objects/fonts/"
FB, FR = ImageFont.truetype(FD + "Lato-Bold.ttf", 30), ImageFont.truetype(FD + "Lato-Regular.ttf", 26)
INK, MUTED, ORANGE = "#2E3442", "#87909A", "#E07E52"
ROWS = [("gt", "Recorded"), ("indep", "Independent"), ("ddpm", "DDPM"), ("ours", "DDPM-hold\n+ G + P (ours)")]
FIG = Path("figures"); FIG.mkdir(exist_ok=True)

for w in sys.argv[1:]:
    d = Path("frames") / w
    rows = [(k, l) for k, l in ROWS if (d / f"{k}_0.png").exists()]
    t0 = Image.open(d / f"{rows[0][0]}_0.png")
    cw, ch = t0.width, t0.height
    box = (int(cw * 0.12), 64, int(cw * 0.88), int(ch * 0.94))      # drop the title bar + empty margins
    tw, th = (box[2] - box[0]) // 2, (box[3] - box[1]) // 2
    LW, G, TOP = 230, 8, 46
    im = Image.new("RGB", (LW + 5 * (tw + G), TOP + len(rows) * (th + G)), "white"); dr = ImageDraw.Draw(im)
    for k, lab in enumerate(["7 %", "27 %", "47 %", "67 %", "87 % of the clip →"]):
        dr.text((LW + k * (tw + G) + tw // 2, 8), lab, font=FR, fill=MUTED, anchor="ma")
    for r, (key, lab) in enumerate(rows):
        y = TOP + r * (th + G)
        dr.multiline_text((LW - 16, y + th // 2), lab, font=FB, fill=ORANGE if "ours" in lab else INK, anchor="rm",
                          align="right", spacing=4)
        for k in range(5):
            fr = Image.open(d / f"{key}_{k}.png").convert("RGB").crop(box).resize((tw, th), Image.LANCZOS)
            im.paste(fr, (LW + k * (tw + G), y))
    im.save(FIG / f"qual_{w}.png", optimize=True); print("saved qual", w, im.size)

# ---------------------------------------------------------------- results plot (column width)
R = {r["model"]: r for r in json.load(open("/scratch/kghasemz/PCGML/runs/eval_report.json"))}
GP = " + guidance + projection"
BLUE, OR, GRAY = "#2a78d6", "#eb6834", "#8a8985"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 7.5, "axes.titleweight": "bold", "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
M = [("success", "Success (%) ↑", "{:.0f}"), ("h_pen_p90", "Human pen. (mm) ↓", "{:.1f}"),
     ("h_spin_rate", "Spin in hand (°/fr) ↓", "{:.1f}"), ("rest_v", "Untouched obj. (mm/fr) ↓", "{:.1f}")]
fig, axs = plt.subplots(2, 2, figsize=(3.33, 2.75))
w = 0.36
for ax, (k, title, fmt) in zip(axs.flat, M):
    a = [R["DDPM"][k], R["DDPM" + GP][k]]; b = [R["DDPM-hold"][k], R["DDPM-hold" + GP][k]]
    b1 = ax.bar([-w / 2, 1 - w / 2], a, w * 0.95, color=BLUE, label="DDPM")
    b2 = ax.bar([w / 2, 1 + w / 2], b, w * 0.95, color=OR, label="DDPM-hold (ours)")
    for bars in (b1, b2):
        for bb in bars:
            ax.annotate(fmt.format(bb.get_height()), (bb.get_x() + bb.get_width() / 2, bb.get_height()), xytext=(0, 1.5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=5.8)
    rec = R["recorded (test)"][k]
    ax.axhline(rec, color=GRAY, ls="--", lw=0.8, label="recorded")
    ax.set_xticks([0, 1], ["plain", "+ G + P"]); ax.set_title(title, loc="left", pad=3)
    ax.set_ylim(0, max(a + b + [rec]) * 1.22); ax.yaxis.grid(True, color="#e6e5e1", lw=0.5); ax.set_axisbelow(True)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.8)
fig.savefig(FIG / "results.pdf"); fig.savefig(FIG / "results.png", dpi=300); print("saved results")
