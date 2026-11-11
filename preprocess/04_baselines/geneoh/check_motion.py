"""Does GeneOH's output hand move? Separate global motion from finger articulation, vs. the raw input."""
import os, pickle, sys
import numpy as np
IO = os.environ.get("PCGML_ROOT", "/scratch/kghasemz/PCGML") + "/geneoh_io"
for tag in sys.argv[1:]:
    d = pickle.load(open(f"{IO}/input/{tag}.pkl", "rb"))
    import glob
    o = np.load(sorted(glob.glob(f"{IO}/output/{tag}/optimized_infos_sv_dict_seed_0_*.npy"))[0], allow_pickle=True).item()
    hin, hout = np.asarray(d["hand_verts"]), np.asarray(o["hand_verts"])
    T = len(hin)

    def local(hv):  # remove global rigid motion per frame (Kabsch to frame 0) -> what remains is finger articulation
        A = hv[0] - hv[0].mean(0); res = []
        for i in range(len(hv)):
            B = hv[i] - hv[i].mean(0)
            U, _, Vt = np.linalg.svd(A.T @ B); Rm = (U @ Vt)
            res.append(np.linalg.norm(A @ Rm - B, axis=1).mean() * 1000)
        return np.array(res)

    print(f"== {tag}  T={T}")
    for name, hv in (("raw", hin), ("geneoh", hout)):
        c = hv.mean(1)
        step = np.linalg.norm(np.diff(c, axis=0), axis=1) * 1000
        art = local(hv)
        print(f"{name:7s} centroid travel total {step.sum():7.1f} mm | per-frame step med {np.median(step):5.2f} mm | "
              f"finger articulation vs frame0: med {np.median(art):5.1f} mm max {art.max():5.1f} mm | "
              f"frames identical to previous: {int((np.abs(np.diff(hv, axis=0)).max(axis=(1, 2)) < 1e-6).sum())}")
    for k in ("theta_var", "rot_var", "transl_var", "bf_ct_theta_var"):
        if k in o:
            a = np.asarray(o[k]); print(f"   {k:16s} shape {a.shape}  per-dim std over frames (mean) {a.std(0).mean():.4f}")
