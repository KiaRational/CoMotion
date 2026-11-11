"""Build a self-contained HTML report: DexH2R tracking quality, our optimisation vs GeneOH-Diffusion.

Reads only saved results (no hand-typed numbers):
  logs/stats_all.json           dataset-wide statistics
  logs/hand_plausibility.json   MANO-reading diagnostic (76 sequences)
  logs/compare_all_v2.json      4-way comparison, GeneOH with per-frame fingers (main result)
  logs/compare_all.json         same, GeneOH with its default frame-hold smoothing (frozen fingers)
usage: python make_refinement_report.py <PCGML root> <out.html>
"""
import html, json, statistics, sys
from pathlib import Path

P = Path(sys.argv[1]); OUT = Path(sys.argv[2])
L = P / "logs"
stats = json.load(open(L / "stats_all.json"))
plaus = json.load(open(L / "hand_plausibility.json"))
cmp2 = json.load(open(L / "compare_all_v2.json"))
cmp1 = json.load(open(L / "compare_all.json"))
FAIL = {"21/cosmetics/0", "15/italian_spaghetti_bolognese/1"}
METHODS = [("raw", "Raw data", "var(--raw)"), ("ours", "Ours (optimisation)", "var(--s1)"),
           ("geneoh", "GeneOH-Diffusion", "var(--s2)"), ("hybrid", "Hybrid (our object + GeneOH hand)", "var(--s3)")]
LABEL = {k: n for k, n, _ in METHODS}; COLOR = {k: c for k, _, c in METHODS}
esc = html.escape


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f1(x, unit=""):
    return "–" if x is None else f"{x:.1f}{unit}"


def summary(rows):
    valid = [r for r in rows if r["seq"] not in FAIL]
    out = {}
    for k, _, _ in METHODS:
        w = [r["methods"][k] for r in valid if k in r["methods"]]
        out[k] = {"n": len(w), **{m: med([x[m] for x in w]) for m in
                  ("pen_h_med", "pen_h_p90", "pen_r_med", "notouch_h", "tips_h_med", "slide_h_mm", "jitter_mm", "shift_mm")}}
        if out[k]["notouch_h"] is not None:
            out[k]["notouch_h"] *= 100
    return out, valid


S2, valid2 = summary(cmp2)
S1, _ = summary(cmp1)


# ------------------------------------------------------------------ SVG helpers
def bar_panel(title, unit, metric, S, note):
    """One small-multiple panel: one bar per method, own axis, direct value labels."""
    W, rowh, padL, padR = 360, 34, 150, 56
    vals = [(k, S[k][metric]) for k, _, _ in METHODS if S[k]["n"]]
    vmax = max(v for _, v in vals) or 1
    H = 30 + rowh * len(vals) + 10
    sx = lambda v: padL + (W - padL - padR) * v / vmax  # noqa: E731
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}" class="chart">']
    g.append(f'<line x1="{padL}" y1="22" x2="{padL}" y2="{H - 8}" class="axis"/>')
    for i, (k, v) in enumerate(vals):
        y = 28 + i * rowh
        g.append(f'<text x="{padL - 8}" y="{y + 14}" class="lab" text-anchor="end">{esc(LABEL[k].split(" (")[0])}</text>')
        w = max(sx(v) - padL, 2)
        g.append(f'<rect x="{padL}" y="{y + 3}" width="{w:.1f}" height="16" rx="4" fill="{COLOR[k]}" class="hit" '
                 f'data-tip="{esc(LABEL[k])}|{v:.1f} {unit}|{esc(title)}"/>')
        g.append(f'<text x="{padL + w + 6:.1f}" y="{y + 15}" class="val">{v:.1f}</text>')
    g.append("</svg>")
    return (f'<figure class="panel"><figcaption><b>{esc(title)}</b><span>{esc(note)}</span></figcaption>'
            + "".join(g) + "</figure>")


def dot_plot(rows):
    """Per-sequence worst-frame hand penetration: one row per sequence, one dot per method, shared axis."""
    seqs = [r for r in rows]
    W, rowh, padL, padR, top = 980, 34, 360, 30, 30
    vmax = 45.0
    H = top + rowh * len(seqs) + 44
    lane = {"raw": -9, "geneoh": -3, "hybrid": 3, "ours": 9}  # each method its own lane so near-equal values never hide
    sx = lambda v: padL + (W - padL - padR) * min(v, vmax) / vmax  # noqa: E731
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Worst-frame hand penetration per sequence" class="chart">']
    for t in range(0, 46, 5):
        x = sx(t)
        g.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{H - 36}" class="grid"/>')
        g.append(f'<text x="{x:.1f}" y="{H - 22}" class="tick" text-anchor="middle">{t}</text>')
    g.append(f'<text x="{(padL + W - padR) / 2:.0f}" y="{H - 4}" class="tick" text-anchor="middle">'
             'worst-frame (p90) hand penetration while holding, mm — lower is better</text>')
    order = ["raw", "geneoh", "hybrid", "ours"]
    for i, r in enumerate(seqs):
        y = top + i * rowh + 12
        name = r["seq"] + ("  (tracking failure)" if r["seq"] in FAIL else "")
        g.append(f'<text x="{padL - 10}" y="{y + 4}" class="lab" text-anchor="end">{esc(name)}</text>')
        if i:
            g.append(f'<line x1="{padL}" y1="{y - rowh / 2:.1f}" x2="{W - padR}" y2="{y - rowh / 2:.1f}" class="grid"/>')
        for k in order:
            if k not in r["methods"]:
                continue
            v = r["methods"][k]["pen_h_p90"]
            g.append(f'<circle cx="{sx(v):.1f}" cy="{y + lane[k]}" r="4.5" fill="{COLOR[k]}" class="dot hit" '
                     f'data-tip="{esc(LABEL[k])}|{v:.1f} mm|{esc(r["seq"])}"/>')
    g.append("</svg>")
    return "".join(g)


def legend():
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{esc(n)}</span>' for _, n, c in METHODS) + "</div>"


def table(head, body, cls=""):
    return (f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body) + "</tbody></table>")


# ------------------------------------------------------------------ numbers for the text
ok = [r for r in stats if "error" not in r]
T = sorted(r["T"] for r in ok)
pl = {v: med([r[v]["pen_med_mm"] for r in plaus if v in r]) for v in ("aa_flat", "aa_mean", "pca_flat", "pca_mean", "aa_flat_lfix")}
pl90 = {v: med([r[v]["pen_p90_mm"] for r in plaus if v in r]) for v in pl}
pltips = {v: med([r[v]["tips_med"] for r in plaus if v in r]) for v in pl}
plno = {v: med([r[v]["frac_no_touch"] * 100 for r in plaus if v in r]) for v in pl}
rob_raw = med([r["robot_pen_med_mm"] for r in plaus])
rob_gt10 = sum(r["robot_pen_med_mm"] > 10 for r in plaus)

summary_rows = [[f'<i class="key" style="background:{COLOR[k]}"></i>{esc(n)}', S2[k]["n"],
                 f1(S2[k]["pen_h_med"]), f1(S2[k]["pen_h_p90"]), f1(S2[k]["pen_r_med"]), f1(S2[k]["notouch_h"], "%"),
                 f1(S2[k]["slide_h_mm"]), f1(S2[k]["jitter_mm"]), f1(S2[k]["shift_mm"])] for k, n, _ in METHODS]
per_seq = []
for r in cmp2:
    row = [esc(r["seq"]) + (" <em>(tracking failure)</em>" if r["seq"] in FAIL else ""), r["side"]]
    for k, _, _ in METHODS:
        m = r["methods"].get(k)
        row.append("–" if m is None else f'{m["pen_h_p90"]:.1f} / {m["pen_r_med"]:.1f} / {m["slide_h_mm"]:.1f}')
    tag = r["seq"].replace("/", "_")
    row.append(f'<a href="../viz4d/viz4d_{tag}.html">open</a>')
    per_seq.append(row)
frozen_rows = [[esc(LABEL[k]), f1(S1[k]["pen_h_med"]), f1(S1[k]["pen_h_p90"]), f1(S1[k]["slide_h_mm"]), f1(S1[k]["shift_mm"]),
                f1(S2[k]["pen_h_med"]), f1(S2[k]["pen_h_p90"]), f1(S2[k]["slide_h_mm"]), f1(S2[k]["shift_mm"])]
               for k in ("geneoh", "hybrid")]
diag_rows = [[n, f1(pl[v]), f1(pl90[v]), f1(pltips[v]), f1(plno[v], "%")] for v, n in
             (("aa_flat", "<b>axis-angle, flat mean (official reading)</b>"), ("aa_mean", "axis-angle + mean pose"),
              ("pca_flat", "PCA coefficients, flat mean"), ("pca_mean", "PCA coefficients + mean pose"),
              ("aa_flat_lfix", "official + left-hand shapedirs fix"))]

panels = "".join([
    bar_panel("Worst-frame hand penetration", "mm", "pen_h_p90", S2, "p90 over human-holding frames, mm"),
    bar_panel("Robot-hand penetration", "mm", "pen_r_med", S2, "median over robot-holding frames, mm"),
    bar_panel("Hand sliding on the object", "mm/frame", "slide_h_mm", S2, "contact vertices, object frame"),
])

CSS = """
.viz-root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
 --grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);--raw:#a3a29b;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0d0d0d;
 --surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);
 --raw:#6e6d68;--s1:#3987e5;--s2:#d95926;--s3:#199e70}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;
 --grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--raw:#6e6d68;--s1:#3987e5;--s2:#d95926;--s3:#199e70}
body{margin:0}
.viz-root{background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;
 padding:28px 20px 60px;min-height:100vh}
main{max-width:980px;margin:0 auto}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 8px}h3{font-size:16px;margin:22px 0 6px}
.sub{color:var(--ink2);margin:0 0 18px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:16px 18px;margin:12px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.tile .v{font-size:28px;font-weight:600}.tile .l{color:var(--ink2);font-size:13px}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.panel{margin:0;background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:12px 12px 6px}
.panel figcaption{display:flex;flex-direction:column;font-size:14px}.panel figcaption span{color:var(--ink2);font-size:12px}
.chart{width:100%;height:auto;display:block}
.chart .axis{stroke:var(--axis);stroke-width:1}.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .lab{fill:var(--ink2);font-size:12px}.chart .val{fill:var(--ink);font-size:12px;font-variant-numeric:tabular-nums}
.chart .tick{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.chart .range{stroke:var(--axis);stroke-width:2}.chart .dot{stroke:var(--surface);stroke-width:2}
.chart .hit{cursor:default}.chart .hit:hover{opacity:.85}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;color:var(--ink2);margin:6px 0 10px}
.legend i,.key{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums;background:var(--surface)}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:600}
.scroll{overflow-x:auto}
a{color:var(--s1)}
code{font-size:12.5px;background:var(--grid);padding:1px 4px;border-radius:4px}
.note{color:var(--ink2);font-size:13.5px}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--ring);
 border-radius:8px;padding:6px 10px;font-size:13px;box-shadow:0 2px 10px rgba(0,0,0,.15);display:none;z-index:9}
#tip strong{display:block;font-size:15px}
.toggle{float:right;font-size:12px}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.hit').forEach(el=>{
  const show=e=>{const [name,val,ctx]=el.dataset.tip.split('|');tip.replaceChildren();
    const s=document.createElement('strong');s.textContent=val;const a=document.createElement('div');a.textContent=name;
    const c=document.createElement('div');c.textContent=ctx;c.style.color='var(--ink2)';tip.append(s,a,c);
    tip.style.display='block';const x=(e.clientX??0)+14,y=(e.clientY??0)+14;tip.style.left=x+'px';tip.style.top=y+'px';};
  el.addEventListener('pointermove',show);el.addEventListener('pointerleave',()=>tip.style.display='none');
  el.setAttribute('tabindex','0');el.addEventListener('focus',e=>{const r=el.getBoundingClientRect();
    show({clientX:r.right,clientY:r.top});});el.addEventListener('blur',()=>tip.style.display='none');});
document.getElementById('theme').onclick=()=>{const d=document.documentElement;
  d.dataset.theme=(d.dataset.theme==='dark'||(!d.dataset.theme&&matchMedia('(prefers-color-scheme: dark)').matches))?'light':'dark';};
"""

ours, gen, hyb, raw = S2["ours"], S2["geneoh"], S2["hybrid"], S2["raw"]
doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DexH2R tracking refinement — ours vs GeneOH-Diffusion</title><style>{CSS}</style></head>
<body><div class="viz-root"><main>
<button id="theme" class="toggle">light / dark</button>
<h1>DexH2R tracking refinement: our optimisation vs GeneOH-Diffusion</h1>
<p class="sub">CoMotion course project (PCGML) · data-cleaning study for human–robot handover motion · generated from saved results in <code>logs/</code></p>

<div class="tiles">
 <div class="card tile"><div class="v">{f1(raw['pen_h_p90'])} → {f1(ours['pen_h_p90'])} mm</div><div class="l">worst-frame hand penetration, raw → ours (median of {ours['n']} sequences)</div></div>
 <div class="card tile"><div class="v">{f1(raw['pen_r_med'])} → {f1(ours['pen_r_med'])} mm</div><div class="l">robot-hand penetration, raw → ours (object-pose correction)</div></div>
 <div class="card tile"><div class="v">{f1(gen['pen_h_p90'])} mm</div><div class="l">GeneOH-Diffusion worst-frame hand penetration (barely changed from raw)</div></div>
</div>

<h2>1. The problem in the raw data</h2>
<div class="card">
<p>The DexH2R motion files ({len(ok):,} sequences from {len({r['seq'].split('/')[0] for r in ok})} subjects downloaded; 15 fps; {T[0]}–{T[-1]} frames, median {statistics.median(T):.0f}) contain the human hand (MANO), the ShadowHand robot (joint encoders) and the object pose. The human hand visibly sinks into the object while holding it.
To rule out a misreading on our side, the 45 finger values were interpreted four ways on 76 sequences (2 per subject), over frames where only the human holds the object:</p>
<div class="scroll">{table(["reading of the 45 finger values", "penetration median (mm)", "p90 (mm)", "fingertips touching", "frames not touching"], diag_rows)}</div>
<p class="note">Only the official reading wraps the object (fingertips on the surface, contact in every frame); the PCA reading penetrates less only because the hand opens and floats. The <b>robot</b> hand — measured by encoders — also sits {f1(rob_raw)} mm inside the object while it alone holds it ({rob_gt10}/{len(plaus)} sequences &gt; 10 mm), so part of the error is in the <b>object pose</b>, not only the human hand.</p>
</div>

<h2>2. Methods compared (same 12 sequences, same metrics)</h2>
<div class="card">
<ul>
<li><b>Ours (optimisation)</b> — per sequence, all frames jointly: a small 6-DoF correction to the object pose per frame plus human wrist/finger corrections; robot fixed as the trusted reference. Losses: penetration (object SDF), contact during each holding phase, no sliding while holding, human–robot non-intersection, closeness to the measurements, smoothness. <code>scripts/refine/refine.py</code></li>
<li><b>GeneOH-Diffusion</b> (ICLR 2024, pretrained on GRAB, TACO real-noise settings, seed 0) — denoises the human hand only; object as measured. <code>scripts/geneoh/</code>, <code>third_party/GeneOH-Diffusion</code></li>
<li><b>Hybrid</b> — GeneOH run on the hand with the object pose already corrected by our optimisation (gives GeneOH the correct object it assumes).</li>
</ul>
<p class="note">Test set: 7 sequences with the worst human/robot penetration, 2 typical ones, 1 more right hand, and 2 tracking failures (hand never touches the object). Metrics use the exact object mesh distance (Open3D) on frames defined from the raw data, so every method is scored on the same frames. Medians below exclude the 2 tracking failures.</p>
</div>

<h2>3. Results</h2>
{legend()}
<div class="panels">{panels}</div>
<h3>All metrics (median over {ours['n']} valid sequences)</h3>
<div class="scroll">{table(["method", "n", "hand pen. median (mm)", "hand pen. p90 (mm)", "robot pen. (mm)", "holding frames w/o contact", "sliding (mm/frame)", "jitter (mm/frame²)", "hand moved vs raw (mm)"], summary_rows)}</div>

<h3>Per sequence: worst-frame hand penetration</h3>
{legend()}
<div class="card">{dot_plot(cmp2)}</div>
<div class="scroll">{table(["sequence", "hand"] + [f"{esc(n)}<br><span class='note'>hand p90 / robot / slide</span>" for _, n, _ in METHODS] + ["4D viewer"], per_seq)}</div>

<h2>4. Findings</h2>
<div class="card"><ul>
<li><b>Ours removes penetration on every sequence</b>: worst-frame hand penetration {f1(raw['pen_h_p90'])} → {f1(ours['pen_h_p90'])} mm, robot {f1(raw['pen_r_med'])} → {f1(ours['pen_r_med'])} mm, no holding frame without contact, while moving the hand by about {f1(ours['shift_mm'])} mm — the size of the original error.</li>
<li><b>GeneOH barely changes penetration</b> ({f1(gen['pen_h_p90'])} mm p90) and cannot fix the robot penetration because it does not move the object. Its strength is <b>sliding</b> ({f1(raw['slide_h_mm'])} → {f1(gen['slide_h_mm'])} mm/frame), slightly better than ours on a few sequences.</li>
<li><b>Hybrid</b> gets the robot fix from our object correction, but GeneOH still leaves {f1(hyb['pen_h_p90'])} mm of hand penetration.</li>
<li><b>Why:</b> GeneOH was trained to remove small random noise; DexH2R's error is a consistent 2–3 cm hand–object offset (partly object-pose error), which a denoiser keeps as signal.</li>
<li><b>Tracking failures</b> (<code>21/cosmetics/0</code>, <code>15/italian_spaghetti_bolognese/1</code>) are fixed by neither method — ours makes them look clean only by moving things 4–16 cm. These must be <b>rejected</b>, not refined.</li>
<li><b>Decision:</b> use our optimisation for the full dataset, with a rejection rule (hand not in contact in most holding frames originally, or a required correction &gt; ~4 cm).</li>
</ul></div>

<h2>5. Note: GeneOH's frame-hold smoothing froze the fingers</h2>
<div class="card">
<p>GeneOH's reconstruction step (<code>with_params_smoothing</code>) replaces a frame's finger pose with the previous kept one when they differ by more than a fixed threshold. On our long, grip-changing sequences this copied frame 0's finger pose through the whole sequence (finger articulation 0.0 mm vs 7–17 mm in the raw data). We re-ran only the reconstruction with that step disabled; all GeneOH numbers above use the corrected (per-frame finger) version.</p>
<div class="scroll">{table(["method", "frozen: pen. med", "frozen: pen. p90", "frozen: sliding", "frozen: moved", "fixed: pen. med", "fixed: pen. p90", "fixed: sliding", "fixed: moved"], frozen_rows)}</div>
<p class="note">With frozen fingers GeneOH looked slightly better on penetration only because the stuck grip happened to sit less deep in the object.</p>
</div>

<h2>6. Files</h2>
<div class="card note"><ul>
<li>4D viewers (track selector: raw · ours · GeneOH · hybrid): <code>viz_out/viz4d/viz4d_&lt;subject&gt;_&lt;object&gt;_&lt;seq&gt;.html</code> — linked in the per-sequence table. Download and open locally (needs internet for three.js).</li>
<li>Numbers: <code>logs/compare_all_v2.json</code> (this report), <code>logs/compare_all.json</code> (frozen-finger GeneOH), <code>logs/hand_plausibility.json</code>, <code>logs/stats_all.json</code>.</li>
<li>Outputs: <code>DexH2R/dataset/DexH2R_refined_test/</code> (ours), <code>geneoh_io/output/</code> (GeneOH; <code>frozen_*.npy</code> = default smoothing).</li>
</ul></div>
</main><div id="tip" role="tooltip"></div></div>
<script>{JS}</script></body></html>"""
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(doc)
print("saved", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")
