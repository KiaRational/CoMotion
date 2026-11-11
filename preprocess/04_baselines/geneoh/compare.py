"""Compare raw vs. our optimisation vs. GeneOH-Diffusion on identical metrics (exact object SDF, open3d).

For every sequence and method: human penetration (median/p90 over human-holding frames), robot penetration
(robot-holding frames), fraction of human-holding frames with no contact, fingertips touching, hand sliding on
the object, temporal jitter (hand vertex acceleration), and deviation from the raw hand (mean vertex shift).
Holding windows come from the raw data (same rule as refine.py) so every method is scored on the same frames.
GeneOH only changes the hand; the object (and robot) stay as measured.

Run from DexH2R/GraspAndMotionet in the dexviz env.
usage: python compare.py <motion_root> <obj_dir> <mano_np_dir> <ours_root> <geneoh_io> <out.json> subj/obj/seq ...
"""
import json, os, sys
from pathlib import Path
import numpy as np, torch, trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "05_refine"))
import refine as R  # noqa: E402  (reuses exact_sdf_fn, phases, metrics, MANO + robot setup)
import mano  # noqa: E402

root, obj_dir, mano_dir, ours_root, gio, out = map(Path, sys.argv[1:7])
hand = R.get_e3m5_handmodel("cpu")
rows = []


def mano_verts(side, mp, T):
    m = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T,
                  flat_hand_mean=True)
    betas = mp[:, 51:].mean(0, keepdim=True).expand(T, -1)
    with torch.no_grad():
        return m(betas=betas, global_orient=mp[:, 3:6], hand_pose=mp[:, 6:51], transl=mp[:, :3]).vertices.numpy()


for s in sys.argv[7:]:
    seq = root / s
    subj, obj_name, idx = seq.parts[-3:]
    tag = f"{subj}_{obj_name}_{idx}"
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)  # noqa: E731
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    q = load(seq / "qpos.pt").float(); op0 = load(seq / "obj_pose.pt").float().numpy()
    mp0 = load(seq / f"{side}_mano.pt").float()
    g = int((seq / "motion_info.yaml").read_text().split(":")[1]); T = op0.shape[0]
    mesh = trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh")
    sdf = R.exact_sdf_fn(mesh)
    with torch.no_grad():
        lv, _ = hand.get_meshes_from_q(q=q, batch_mode=True)
    rv = torch.cat([v.cpu()[:, ::6] for v in lv], dim=1).numpy()

    hv0 = mano_verts(side, mp0, T)
    dmin = np.array([sdf(((hv0[i] - op0[i, :3, 3]) @ op0[i, :3, :3])).min() for i in range(T)])
    h_on, rel, hold_h, hold_r = R.phases(dmin, g, T, R.CFG["contact_mm"] / 1000)
    co = hold_h & hold_r

    methods = {"raw": (hv0, op0)}
    od = ours_root / subj / obj_name / idx
    if (od / "obj_pose.pt").exists():
        methods["ours"] = (mano_verts(side, load(od / f"{side}_mano.pt").float(), T), load(od / "obj_pose.pt").float().numpy())
    cd_ = Path(os.environ.get("GFM_ROOT", "")) / subj / obj_name / idx  # CHOIR stage 2 (GraspFlowMatching)
    if os.environ.get("GFM_ROOT") and (cd_ / f"{side}_mano.pt").exists():
        methods["choir_gfm"] = (mano_verts(side, load(cd_ / f"{side}_mano.pt").float(), T), op0)
    co_ = Path(os.environ.get("GFM_OURS_ROOT", "")) / subj / obj_name / idx  # cascade: CHOIR GFM -> our optimiser
    if os.environ.get("GFM_OURS_ROOT") and (co_ / "obj_pose.pt").exists():
        methods["choir_then_ours"] = (mano_verts(side, load(co_ / f"{side}_mano.pt").float(), T),
                                      load(co_ / "obj_pose.pt").float().numpy())
    gf = sorted((gio / "output" / tag).glob("optimized_infos_sv_dict_seed_0_*.npy"))
    if gf:
        go = np.load(gf[0], allow_pickle=True).item()
        ghv = np.asarray(go["hand_verts"], np.float64)
        if len(ghv) == T:
            methods["geneoh"] = (ghv, op0)
        else:
            print(f"{tag}: GeneOH output has {len(ghv)} frames, expected {T}; skipped", flush=True)
    # hybrid: object pose from our optimisation, human hand from GeneOH run on that corrected object
    hf = sorted((gio / "output" / f"{tag}_objfix").glob("optimized_infos_sv_dict_seed_0_*.npy"))
    if hf and "ours" in methods:
        hhv = np.asarray(np.load(hf[0], allow_pickle=True).item()["hand_verts"], np.float64)
        if len(hhv) == T:
            methods["hybrid"] = (hhv, methods["ours"][1])

    r = {"seq": s, "side": side, "T": T, "hold_h": [h_on, rel], "methods": {}}
    for name, (hv, op) in methods.items():
        m = R.metrics(hv, rv, op[:, :3, :3], op[:, :3, 3], sdf, hold_h, hold_r, co)
        acc = np.linalg.norm(hv[2:] - 2 * hv[1:-1] + hv[:-2], axis=-1).mean(-1) * 1000
        m["jitter_mm"] = float(np.median(acc))
        m["shift_mm"] = float(np.linalg.norm(hv - hv0, axis=-1).mean() * 1000)
        m["shift_hold_mm"] = float(np.linalg.norm(hv[hold_h] - hv0[hold_h], axis=-1).mean() * 1000) if hold_h.any() else 0.0
        r["methods"][name] = m
    rows.append(r)
    line = " | ".join(f"{k}: pen {v['pen_h_med']:.1f}/{v['pen_h_p90']:.1f} rob {v['pen_r_med']:.1f} "
                      f"notouch {v['notouch_h']:.2f} slide {v['slide_h_mm']:.1f} jit {v['jitter_mm']:.2f} "
                      f"shift {v['shift_mm']:.1f}" for k, v in r["methods"].items())
    print(f"{s:36s} {line}", flush=True)
json.dump(rows, open(out, "w"), indent=1)
print("saved", out)
