"""Two-panel architecture figure in the style of diffusion-transformer papers (DiT / MDM):
  (a) overall: condition token groups + x_t, K -> F -> [t ; frame tokens] + pos. enc. -> Transformer block x 12
      -> LayerNorm -> G -> x^_0
  (b) the block in the original Transformer style: LN -> multi-head self-attention -> Add, LN -> cross-attention to
      each condition group (summed) -> Add, LN -> feed-forward -> Add
Matches CoMotion/model/networks.py (CondTransformer, CondBlock). Same palette, fonts and pictures as the slide figures.
usage: python paper_arch2.py   (cwd = pres/)  -> ../report/figures/arch2.png"""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FD = "/scratch/kghasemz/PCGML/renders/objects/fonts/"
_f = {}
def font(n, s):
    if (n, s) not in _f: _f[n, s] = ImageFont.truetype(FD + n, s)
    return _f[n, s]
B = lambda s: font("Lato-Bold.ttf", s)            # noqa: E731
R = lambda s: font("Lato-Regular.ttf", s)         # noqa: E731
M = lambda s: font("DejaVuSerif-Italic.ttf", s)   # noqa: E731
INK, TEXT, MUTED, LINE = "#2E3442", "#454D57", "#87909A", "#7D8792"
KHAKI, KHAKI_D, PEACH = "#DCD3B0", "#B9AD80", "#FBE6D2"
G_HUM, G_ROB, G_OBJ, G_INT = "#E8B38C", "#7C8590", "#8EAEDC", "#93C4AC"
SA_C, CA_C, FF_C, LN_C, TRAP = "#F7C9A4", "#F9DCC4", "#CFE0F3", "#EDE6C8", "#B5BDAA"
RES = "#C08A63"
W, H = 2040, 1080
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
A = Path("archref")


def pic(n):
    p = Image.open(A / f"m_{n}.png").convert("RGBA"); return p.crop(p.getbbox())


def speckle(p, seed=0):
    rng = np.random.default_rng(seed); a = np.array(p).astype(np.float32)
    g = a[..., :3].mean(-1, keepdims=True) * 0.55 + 70
    keep = rng.random(a.shape[:2]) < 0.5; g = np.clip(g + rng.normal(0, 35, g.shape), 0, 255)
    return Image.fromarray(np.concatenate([np.repeat(g, 3, -1), a[..., 3:] * keep[..., None]], -1).astype(np.uint8), "RGBA")


def paste(p, b):
    x0, y0, x1, y1 = b; k = min((x1 - x0) / p.width, (y1 - y0) / p.height)
    q = p.resize((max(1, int(p.width * k)), max(1, int(p.height * k))), Image.LANCZOS)
    im.paste(q, (int(x0 + (x1 - x0 - q.width) / 2), int(y0 + (y1 - y0 - q.height) / 2)), q)


def box(b, fill, r=14, outline=None, w=2):
    d.rounded_rectangle(b, r, fill=fill, outline=outline, width=w if outline else 0)


def t(xy, s, f, fill=INK, anchor="la", spacing=4):
    if any(c in "ₜ₀ₖ" for c in s) and "Lato" in f.path:
        f = font("DejaVuSans-Bold.ttf" if "Bold" in f.path else "DejaVuSans.ttf", int(f.size * 0.92))
    d.multiline_text(xy, s, font=f, fill=fill, anchor=anchor, spacing=spacing,
                     align="center" if anchor[0] == "m" else ("right" if anchor[0] == "r" else "left"))


def arrow(pts, color=INK, w=3, head=14):
    d.line(pts, fill=color, width=w, joint="curve")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]; a = math.atan2(y1 - y0, x1 - x0)
    d.polygon([(x1, y1), (x1 - head * math.cos(a - 0.42), y1 - head * math.sin(a - 0.42)),
               (x1 - head * math.cos(a + 0.42), y1 - head * math.sin(a + 0.42))], fill=color)


def plus(c, r=15):
    x, y = c; d.ellipse([x - r, y - r, x + r, y + r], fill="white", outline=INK, width=3)
    d.line([x - r + 5, y, x + r - 5, y], fill=INK, width=3); d.line([x, y - r + 5, x, y + r - 5], fill=INK, width=3)


def trap(cx, y0, y1, wt, wb, label):
    d.polygon([(cx - wb / 2, y1), (cx + wb / 2, y1), (cx + wt / 2, y0), (cx - wt / 2, y0)], fill=TRAP)
    t((cx, (y0 + y1) / 2), label, B(24), INK, anchor="mm")


def token_bar(b, bands=True, n=11):
    x0, y0, x1, y1 = b; box(b, KHAKI, r=12)
    xx = x0 + 12
    for i in range(n):
        if i == 0:
            d.rounded_rectangle([xx, y0 + 10, xx + 22, y1 - 10], 4, fill="#5E5A6E"); xx += 32; continue
        hh = y1 - y0 - 20; yy = y0 + 10
        for c, fr in ((G_HUM, 0.56), (G_ROB, 0.24), (G_OBJ, 0.20)):
            d.rectangle([xx, yy, xx + 20, yy + hh * fr - 2], fill=c); yy += hh * fr
        xx += 26
    return xx


# =============================================================== (a) overall
t((24, 18), "(a) CoMotion denoiser", B(32), INK)
# conditions column (compact): icon | name + inputs | encoder | tokens
CX0, CX1 = 24, 650
box([CX0, 120, CX1, 770], "#EEF2F8", r=22)
t((46, 134), "Conditions → token groups", B(26), INK)
rows = [("Human hand", "β · side · start pose", "MLP(β) · emb(side) · MLP(start)", 3, G_HUM, ["189"]),
        ("Robot hand", "start pose", "MLP(start)", 1, G_ROB, ["185"]),
        ("Object", "BPS shape · start pose · point cloud", "MLP(BPS) · MLP(start) · PointEncoder", 66, G_OBJ, ["182"]),
        ("Direction", "H→R or R→H", "embedding", 1, G_INT, ["178", "175"])]


def wrap(s, f, w):
    out, cur = [], ""
    for wd in s.split():
        cc = (cur + " " + wd).strip()
        if d.textlength(cc, font=f) > w and cur: out.append(cur); cur = wd
        else: cur = cc
    return "\n".join(out + [cur])


ry = 176; rh = 148
cond_y = []
for name, sub, enc, n, c, icons in rows:
    cy = ry + (rh - 12) / 2
    box([40, ry, CX1 - 16, ry + rh - 12], "#F8FAFC", r=14)
    if len(icons) == 1:
        paste(pic(icons[0]), [48, ry + 10, 140, ry + rh - 22])
    else:
        paste(pic(icons[0]), [46, cy - 26, 90, cy + 26]); arrow([(92, cy), (104, cy)], "#2E5A9D", 4, 9)
        paste(pic(icons[1]), [106, cy - 28, 146, cy + 28])
    t((152, ry + 12), name, B(24), INK)
    t((152, ry + 44), wrap(sub, R(19), 150), R(19), MUTED, spacing=3)
    et = wrap(enc, R(19), 150); nl = et.count("\n") + 1; eh = 20 + 23 * nl
    arrow([(300, cy), (318, cy)], LINE, 2, 9)
    box([320, cy - eh / 2, 482, cy + eh / 2], "#FFFFFF", r=10, outline="#DDE2E8", w=2)
    t((332, cy - eh / 2 + 10), et, R(19), TEXT, spacing=4)
    arrow([(484, cy), (504, cy)], LINE, 2, 9)
    for i in range(min(n, 3)):
        d.rounded_rectangle([510 + i * 24, cy - 24, 510 + i * 24 + 18, cy - 6], 4, fill=c)
    if n > 3: t((510 + 3 * 24, cy - 15), "…", B(20), INK, anchor="lm")
    t((510, cy + 4), f"{n} token" + ("s" if n > 1 else ""), R(19), MUTED)
    cond_y.append(cy)
    ry += rh
# main column
MX = 920; BW = 380
# output
paste(pic("147"), [MX - 160, 88, MX - 56, 150]); paste(pic("142"), [MX - 52, 88, MX + 52, 150]); paste(pic("136"), [MX + 56, 88, MX + 160, 150])
t((MX + 176, 92), "x̂₀", M(32), INK); t((MX + 176, 130), "clean motion", R(20), MUTED)
arrow([(MX, 196), (MX, 156)])
trap(MX, 196, 244, BW, 260, "G · MLP 512 → 141")
arrow([(MX, 296), (MX, 248)])
box([MX - 130, 296, MX + 130, 340], LN_C, r=10); t((MX, 318), "LayerNorm", R(23), INK, anchor="mm")
arrow([(MX, 380), (MX, 344)])
# transformer block (collapsed)
TB = [MX - BW / 2, 380, MX + BW / 2, 700]
box(TB, PEACH, r=22, outline="#E3B890", w=3)
t((MX, 470), "Transformer block", B(32), "#A0562C", anchor="mm")
t((MX, 520), "self-attention over frames\ncross-attention to each group\nfeed-forward", R(22), "#8A5A2E", anchor="ma", spacing=6)
t((TB[2] - 18, 394), "× 12", B(30), "#A0562C", anchor="ra")
# conditions -> block
for y, c in zip(cond_y, (G_HUM, G_ROB, G_OBJ, G_INT)):
    yy = 430 + (y - cond_y[0]) / (cond_y[-1] - cond_y[0]) * 220
    vx = CX1 + 14 + 12 * [G_HUM, G_ROB, G_OBJ, G_INT].index(c)
    arrow([(CX1, y), (vx, y), (vx, yy), (TB[0] - 2, yy)], c, 4, 13)
t((CX1 + 6, cond_y[0] - 8), "K, V", M(22), INK, anchor="lb")
# input side
arrow([(MX, 784), (MX, 704)])
t((MX + 12, 744), "Q", M(22), INK)
xx = token_bar([MX - BW / 2, 784, MX + BW / 2, 846])
t((MX + BW / 2 + 12, 815), "zₜ", M(30), INK, anchor="lm")
t((MX + BW / 2 + 56, 815), "+ pos. enc.", R(21), MUTED, anchor="lm")
box([MX - BW / 2 - 108, 790, MX - BW / 2 - 18, 840], "#EEEAF4", r=10); t((MX - BW / 2 - 63, 815), "t → MLP", R(21), INK, anchor="mm")
arrow([(MX - BW / 2 - 18, 815), (MX - BW / 2 + 10, 815)], "#5E5A6E", 3, 11)
t((MX - BW / 2 + 2, 856), "one token = one frame of all three agents", R(20), "#8A5A2E")
arrow([(MX, 934), (MX, 850 + 32)])
trap(MX, 886, 934, 260, BW, "F · MLP 282 → 512")
arrow([(MX, 966), (MX, 938)])
for i, n in enumerate(("147", "142", "136")):
    paste(speckle(pic(n), i), [MX - 160 + i * 108, 970, MX - 56 + i * 108, 1032])
t((MX + 176, 974), "xₜ, K", M(28), INK); t((MX + 176, 1010), "noisy motion + mask", R(20), MUTED)

# =============================================================== (b) transformer block
t((1300, 18), "(b) Transformer block", B(32), INK)
OB = [1380, 80, 1850, 1000]
box(OB, "#FDF3EA", r=22, outline="#E3B890", w=3)
t((OB[0] - 14, 560), "× 12", B(30), INK, anchor="rm")
BX = 1615; bw = 330; L0, L1 = BX - bw / 2, BX + bw / 2
RX = OB[0] + 34                       # residual rail
yin = 1040
arrow([(BX, 1076), (BX, 1000)])
t((BX + 14, 1044), "z (161 tokens)", R(21), MUTED, anchor="lm")


def sub(y_top, h, label, color, ln_gap=18, ln_h=40):
    """LN box below a sublayer box; returns (sublayer box, LN box)"""
    s = [L0, y_top, L1, y_top + h]; ln = [L0 + 40, y_top + h + ln_gap, L1 - 40, y_top + h + ln_gap + ln_h]
    box(s, color, r=12, outline="#D9B08C", w=2); t((BX, y_top + h / 2), label, B(24), INK, anchor="mm", spacing=4)
    box(ln, LN_C, r=10); t((BX, ln[1] + ln_h / 2), "LayerNorm", R(22), INK, anchor="mm")
    arrow([(BX, ln[1] - 1), (BX, s[3] + 1)])
    return s, ln


# bottom -> top: self-attention, cross-attention, feed-forward
s1, n1 = sub(830, 86, "Multi-head\nself-attention", SA_C)
s2, n2 = sub(536, 120, "Cross-attention\nto each group, summed", CA_C)
s3, n3 = sub(242, 86, "Feed-forward\n512 → 1024 → 512", FF_C)
arrow([(BX, 1000), (BX, n1[3] + 1)])
for s, n, nxt in ((s1, n1, n2), (s2, n2, n3), (s3, n3, None)):
    py = s[1] - 40
    plus((BX, py))
    arrow([(BX, s[1] - 1), (BX, py + 16)]) if False else d.line([(BX, s[1]), (BX, py + 15)], fill=INK, width=3)
    top = nxt[3] + 1 if nxt else 110
    arrow([(BX, py - 15), (BX, top)])
    # residual: from the input of this LN (below it) around the left to the Add
    ry0 = n[3] + 22
    d.line([(BX, ry0), (RX, ry0), (RX, py)], fill=RES, width=3)
    arrow([(RX, py), (BX - 17, py)], RES, 3, 11)
t((BX + 14, 96), "z′", M(26), INK, anchor="lm")
# K, V from the condition groups into the cross-attention
kx = OB[2] + 120
t((OB[2] + (W - OB[2]) / 2, s2[1] - 84), "K, V = LN(Cₖ)\nfrom the\ncondition groups", R(21), MUTED, anchor="ma")
for i, c in enumerate((G_HUM, G_ROB, G_OBJ, G_INT)):
    y = s2[1] + 22 + i * 26
    arrow([(kx, y), (L1 + 2, y)], c, 4, 11)

t((BX + 12, n2[1] - 20), "Q", M(21), INK)
# zoom lines from (a) to (b)
for (x0, y0), (x1, y1) in (((TB[2], TB[1]), (OB[0], OB[1] + 30)), ((TB[2], TB[3]), (OB[0], 760))):
    n = 40
    for k in range(0, n, 2):
        a0, a1 = k / n, (k + 1) / n
        d.line([(x0 + (x1 - x0) * a0, y0 + (y1 - y0) * a0), (x0 + (x1 - x0) * a1, y0 + (y1 - y0) * a1)], fill="#C9B6A0", width=2)

out = Path("../report/figures"); out.mkdir(parents=True, exist_ok=True)
im.save(out / "arch2.png", optimize=True); print("saved arch2.png", im.size)
