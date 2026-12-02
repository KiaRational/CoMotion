"""In-hand rigidity and resting-object diagnostics on sampled / recorded windows (features.npy, canonical frame).

Per sequence, from the contact flags stored with the motion (recorded flags for gt, the model's own flags otherwise):
  spin      rotation of the object in the holding hand's frame between consecutive held frames (deg/frame)
  slide     translation of the object in the holding hand's frame between consecutive held frames (mm/frame)
  spin_cum  largest rotation of the object in the hand frame relative to the first frame of the hold (deg)
  rest_v    object speed while no hand holds it (mm/frame) and rest_w its rotation speed (deg/frame)
usage: python check_hold.py name=<dir> ...   (dir = <mode dir> holding <subj>/<obj>/<seq>/features.npy)
"""
import json, sys
from pathlib import Path
import numpy as np

S = {"h_root": (0, 3), "h_rot": (3, 9), "r_pos": (162, 165), "r_rot": (165, 171), "o_pos": (193, 196), "o_rot": (196, 202),
     "contact": (301, 303)}


def r6(d):
    a, b = d[..., :3], d[..., 3:]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    y = b - (x * b).sum(-1, keepdims=True) * x; y /= np.linalg.norm(y, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


def ang(Ra, Rb):  # rotation angle between [...,3,3] (deg)
    c = (np.einsum("...ji,...ji->...", Ra, Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def seq_stats(f):
    g = lambda k: f[:, slice(*S[k])]  # noqa: E731
    Ro, o = r6(g("o_rot")), g("o_pos")
    c = g("contact") > 0.5
    out = {}
    for k, (p, r) in enumerate((("h_root", "h_rot"), ("r_pos", "r_rot"))):
        Rh = r6(g(r)); ph = g(p)
        Rrel = np.einsum("tji,tjk->tik", Rh, Ro); prel = np.einsum("tji,tj->ti", Rh, o - ph)
        held = c[1:, k] & c[:-1, k]
        spin = ang(Rrel[1:], Rrel[:-1]); slide = np.linalg.norm(prel[1:] - prel[:-1], axis=-1) * 1000
        nm = "hr"[k]
        if held.any():
            out[f"{nm}_spin_p90"] = float(np.percentile(spin[held], 90)); out[f"{nm}_slide_p90"] = float(np.percentile(slide[held], 90))
            out[f"{nm}_spin_mean"] = float(spin[held].mean()); out[f"{nm}_slide_mean"] = float(slide[held].mean())
            # cumulative: longest hold run, rotation relative to its first frame
            idx = np.where(c[:, k])[0]; runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1); run = max(runs, key=len)
            out[f"{nm}_spin_cum"] = float(ang(Rrel[run], Rrel[run[0]][None]).max())
            out[f"{nm}_slide_cum"] = float(np.linalg.norm(prel[run] - prel[run[0]], axis=-1).max() * 1000)
    rest = ~c[1:].any(1) & ~c[:-1].any(1)
    v = np.linalg.norm(o[1:] - o[:-1], axis=-1) * 1000; w = ang(Ro[1:], Ro[:-1])
    if rest.any():
        out["rest_v_p90"] = float(np.percentile(v[rest], 90)); out["rest_w_p90"] = float(np.percentile(w[rest], 90))
        out["rest_frames"] = int(rest.sum())
    out["obj_v_p90"] = float(np.percentile(v, 90))
    return out


rows = []
for arg in sys.argv[1:]:
    name, d = arg.split("=", 1)
    R = []
    for fp in sorted(Path(d).glob("*/*/*/features.npy")):
        info = json.load(open(fp.parent / "sample_info.json"))
        R.append({"dir": info["direction"], **seq_stats(np.load(fp))})
    rows.append((name, R))
keys = ["h_spin_p90", "h_spin_cum", "h_slide_p90", "h_slide_cum", "r_spin_p90", "r_spin_cum", "r_slide_p90", "r_slide_cum",
        "rest_v_p90", "rest_w_p90", "obj_v_p90"]
for dr in ("H->R", "R->H"):
    print(f"\n### {dr}  (median over sequences; spin deg/frame, *_cum = max over the hold, slide mm/frame, rest = no hand holds)")
    print("| model | n | " + " | ".join(keys) + " |"); print("|---|---|" + "---|" * len(keys))
    for name, R in rows:
        x = [r for r in R if r["dir"] == dr]
        med = lambda k: np.nanmedian([r.get(k, np.nan) for r in x]) if x else np.nan  # noqa: E731
        print(f"| {name} | {len(x)} | " + " | ".join(f"{med(k):.2f}" for k in keys) + " |")
