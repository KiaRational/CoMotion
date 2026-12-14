"""'Magnet' check: does the object move towards the giver's hand right before the first grasp?
For every sample: t0 = first frame the giver's holding flag is on (H->R: human, R->H: robot).
  rest_mm_fr   mean object speed over frames [0, t0-K) (object should rest on the table)
  pre_mm       object displacement over the K frames before t0 (the approach)
  toward_mm    component of that displacement towards the giver's wrist / palm (positive = pulled to the hand)
  jump_pct     % of samples with pre_mm > 10 mm
usage: python pregrasp_motion.py <K> <name>=<dir with */*/*_*_* samples> ...
"""
import json, sys
from pathlib import Path
import numpy as np, torch

K = int(sys.argv[1])
rows, sanity = [], []
for arg in sys.argv[2:]:
    name, root = arg.split("=", 1)
    res = []
    for sd in sorted(Path(root).glob("*/*/*_*_*")):
        try:
            op = torch.load(sd / "obj_pose.pt", map_location="cpu", weights_only=False).float().numpy()
            f = np.load(sd / "features.npy")
            info = json.load(open(sd / "sample_info.json"))
        except Exception:
            continue
        flags = f[:, 301:303] > 0.5
        h2r = info.get("direction", "H->R") == "H->R" if "direction" in info else "_h2r_" in sd.name
        g = 0 if h2r else 1
        on = np.nonzero(flags[:, g])[0]
        if len(on) == 0 or on[0] < K + 2:
            continue
        t0 = int(on[0]); o = f[:, 193:196]   # same (feature) frame as the hand keypoints
        # giver wrist (human joint 0) / palm (robot keypoint 0) and the object, from the de-normalised features
        hand = f[:, 0:3] if g == 0 else f[:, 162:165]   # h_root / r_pos (world, same frame as o_pos)
        if not sanity:
            print("sanity: object path length features vs obj_pose (mm)", float(np.linalg.norm(np.diff(f[:, 193:196], axis=0), axis=1).sum() * 1000), float(np.linalg.norm(np.diff(op[:, :3, 3], axis=0), axis=1).sum() * 1000), flush=True)
            sanity.append(1)
        d = o[t0] - o[t0 - K]
        u = hand[t0 - K] - o[t0 - K]; gap0 = np.linalg.norm(u); u = u / max(gap0, 1e-9)
        by_obj = gap0 - np.linalg.norm(hand[t0 - K] - o[t0])      # gap closed by the object moving
        by_hand = gap0 - np.linalg.norm(hand[t0] - o[t0 - K])     # gap closed by the hand moving
        rest = np.linalg.norm(np.diff(o[: t0 - K + 1], axis=0), axis=1).mean() * 1000 if t0 - K > 1 else np.nan
        res.append((np.linalg.norm(d) * 1000, float(d @ u) * 1000, rest, by_obj * 1000, by_hand * 1000))
    r = np.array(res)
    row = dict(setup=name, n=len(r), pre_mm=float(np.mean(r[:, 0])), toward_mm=float(np.mean(r[:, 1])),
               jump_pct=float((r[:, 0] > 10).mean() * 100), rest_mm_fr=float(np.nanmean(r[:, 2])), gap_by_obj=float(np.mean(r[:, 3])), gap_by_hand=float(np.mean(r[:, 4])))
    rows.append(row); print(json.dumps(row), flush=True)
print(f"\n| setup | n | object moved in the {K} frames before the grasp (mm) | towards the hand (mm) | > 10 mm (%) | rest speed before (mm/fr) | gap closed by object (mm) | gap closed by hand (mm) |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['setup']} | {r['n']} | {r['pre_mm']:.1f} | {r['toward_mm']:.1f} | {r['jump_pct']:.0f} | {r["rest_mm_fr"]:.2f} | {r["gap_by_obj"]:.1f} | {r["gap_by_hand"]:.1f} |")
