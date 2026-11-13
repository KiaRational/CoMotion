"""Interactive 4D (3D + time) viewer for DexH2R sequences: one self-contained HTML per sequence (three.js).

Robot: ShadowHand link meshes stored once (frame-0 pose) + one rigid 4x4 per link per frame (Kabsch fit,
residual reported). Human: MANO vertices per frame. Object: mesh once + obj_pose per frame.
Also stores human/robot-to-object distances so the page can show contact + handover phase, and a
forward / reversed (synthetic R->H) playback toggle.

Run from DexH2R/GraspAndMotionet (the repo hand model resolves assets relative to cwd).
usage: python viz4d.py <motion_root> <obj_model_dir> <mano_np_dir> <template.html> <out_dir> subj/obj/seq ...
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
import open3d as o3d
import os

_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{"map_location": "cpu", **k})
sys.path.insert(0, str(Path.cwd()))
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

FPS = 15
REFINED = Path(os.environ['REFINED']) if os.environ.get('REFINED') else None
GENEOH = Path(os.environ['GENEOH_IO']) if os.environ.get('GENEOH_IO') else None
# SAMPLE_TRACKS: JSON list of [name, samples_mode_root, "h2r"|"r2h"]; the base sequence is subj/obj/<idx>_h2r_<k>
SAMPLE_TRACKS = json.loads(os.environ["SAMPLE_TRACKS"]) if os.environ.get("SAMPLE_TRACKS") else []
H_CONTACT, R_CONTACT = 0.02, 0.02  # metres


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def kabsch(A, B):
    """A [n,3] canonical, B [T,n,3] -> R [T,3,3], t [T,3] with B ~= A @ R^T + t."""
    ca, cb = A.mean(0), B.mean(1)
    H = np.einsum("ni,tnj->tij", A - ca, B - cb[:, None])
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("tij,tjk->tik", Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))))
    D = np.tile(np.eye(3), (len(B), 1, 1)); D[:, 2, 2] = d
    R = Vt.transpose(0, 2, 1) @ D @ U.transpose(0, 2, 1)
    t = cb - np.einsum("tij,j->ti", R, ca)
    return R, t


def export(seq, obj_dir, mano_dir, hand):
    subj, obj_name, idx = seq.parts[-3:]
    load = lambda f: torch.load(seq / f, weights_only=False)  # noqa: E731
    qpos = load("qpos.pt").float()
    obj_pose = load("obj_pose.pt").float().numpy()
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mp = load(f"{side}_mano.pt").float()
    grasp = int((seq / "motion_info.yaml").read_text().split(":")[1])
    T = obj_pose.shape[0]

    with torch.no_grad():
        link_v, link_f = hand.get_meshes_from_q(q=qpos, batch_mode=True)
    links, mats, max_res, base_v0 = [], [], 0.0, []
    robot_all = []
    for v, f in zip(link_v, link_f):
        v = v.cpu().numpy().astype(np.float64); f = f.cpu().numpy()
        if v.shape[1] < 3:
            continue
        R, t = kabsch(v[0], v)
        res = np.abs(np.einsum("tij,nj->tni", R, v[0]) + t[:, None] - v).max()
        max_res = max(max_res, float(res))
        M = np.zeros((T, 4, 4)); M[:, :3, :3] = R; M[:, :3, 3] = t; M[:, 3, 3] = 1
        links.append({"v": b64(v[0], np.float32), "f": b64(f, np.uint32)})
        base_v0.append(v[0])
        mats.append(M.transpose(0, 2, 1).reshape(T, 16))  # column-major for three.js Matrix4.fromArray
        robot_all.append(v[:, :: max(1, v.shape[1] // 200)])
    robot_pts = np.concatenate(robot_all, axis=1)

    mm = mano.load(model_path=str(mano_dir / f"MANO_{side.upper()}.pkl"), num_pca_comps=45, batch_size=T,
                   flat_hand_mean=True)
    obj = trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh")
    obj_v = np.asarray(obj.vertices); obj_f = np.asarray(obj.faces)
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(obj_v.astype(np.float32)), o3d.core.Tensor(obj_f.astype(np.uint32)))

    def signed_min(pts, pose):  # min signed distance of points to the posed object (negative = penetration)
        inv = np.linalg.inv(pose)
        loc = (pts @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32)
        return float(rc.compute_signed_distance(o3d.core.Tensor(loc), nsamples=3).numpy().min())

    def track_verts(mv, wr, pose_):
        dh = np.array([signed_min(mv[i], pose_[i]) for i in range(T)])
        dr = np.array([signed_min(robot_pts[i], pose_[i]) for i in range(T)])
        return mv, wr, dh, dr

    def track(mp_, pose_):
        with torch.no_grad():
            o = mm(betas=mp_[:, 51:], global_orient=mp_[:, 3:6], hand_pose=mp_[:, 6:51], transl=mp_[:, :3])
        return track_verts(o.vertices.numpy(), o.joints[:, 0].numpy(), pose_)

    def variant(name, mv, wr, pose_):
        _, _, dh, dr = track_verts(mv, wr, pose_)
        return {"name": name, "manoV": b64(mv, np.float32),
                "objPose": b64(pose_.transpose(0, 2, 1).reshape(T, 16), np.float32),
                "wrist": b64(wr, np.float32), "dH": dh.round(4).tolist(), "dR": dr.round(4).tolist()}

    mano_v, wrist, d_h, d_r = track(mp, obj_pose)
    variants = []  # alternative tracks shown via the viewer's selector (raw is always available)
    rseq = REFINED / subj / obj_name / idx if REFINED else None
    if rseq is not None and (rseq / "obj_pose.pt").exists():
        rpose = torch.load(rseq / "obj_pose.pt", weights_only=False).float().numpy()
        rmp = torch.load(rseq / f"{side}_mano.pt", weights_only=False).float()
        with torch.no_grad():
            o = mm(betas=rmp[:, 51:], global_orient=rmp[:, 3:6], hand_pose=rmp[:, 6:51], transl=rmp[:, :3])
        variants.append(variant("ours (optimisation)", o.vertices.numpy(), o.joints[:, 0].numpy(), rpose))
    gseq = Path(os.environ["GFM_ROOT"]) / subj / obj_name / idx if os.environ.get("GFM_ROOT") else None
    if gseq is not None and (gseq / f"{side}_mano.pt").exists():  # CHOIR stage 2: hand slid along camera ray
        gmp = torch.load(gseq / f"{side}_mano.pt", weights_only=False).float()
        with torch.no_grad():
            o = mm(betas=gmp[:, 51:], global_orient=gmp[:, 3:6], hand_pose=gmp[:, 6:51], transl=gmp[:, :3])
        variants.append(variant("Open-CHOIR stage 2 (GFM)", o.vertices.numpy(), o.joints[:, 0].numpy(), obj_pose))
    cseq = Path(os.environ["GFM_OURS_ROOT"]) / subj / obj_name / idx if os.environ.get("GFM_OURS_ROOT") else None
    if cseq is not None and (cseq / "obj_pose.pt").exists():  # cascade: Open-CHOIR GFM -> our optimisation
        cmp_ = torch.load(cseq / f"{side}_mano.pt", weights_only=False).float()
        cpose = torch.load(cseq / "obj_pose.pt", weights_only=False).float().numpy()
        with torch.no_grad():
            o = mm(betas=cmp_[:, 51:], global_orient=cmp_[:, 3:6], hand_pose=cmp_[:, 6:51], transl=cmp_[:, :3])
        variants.append(variant("Open-CHOIR GFM -> ours", o.vertices.numpy(), o.joints[:, 0].numpy(), cpose))
    if GENEOH:
        gf = sorted((GENEOH / "output" / f"{subj}_{obj_name}_{idx}").glob("optimized_infos_sv_dict_seed_0_*.npy"))
        if gf:
            go = np.load(gf[0], allow_pickle=True).item()
            gv = np.asarray(go["hand_verts"], np.float64)
            if len(gv) == T:  # GeneOH changes only the hand; object stays as measured
                variants.append(variant("GeneOH-Diffusion", gv, np.asarray(go["hand_joints"])[:, 0], obj_pose))
        hf = sorted((GENEOH / "output" / f"{subj}_{obj_name}_{idx}_objfix").glob("optimized_infos_sv_dict_seed_0_*.npy"))
        if hf and rseq is not None and (rseq / "obj_pose.pt").exists():
            ho = np.load(hf[0], allow_pickle=True).item()
            hv_ = np.asarray(ho["hand_verts"], np.float64)
            if len(hv_) == T:  # hybrid: our corrected object + GeneOH hand
                variants.append(variant("hybrid (our object + GeneOH hand)", hv_, np.asarray(ho["hand_joints"])[:, 0], rpose))

    if SAMPLE_TRACKS:  # generated samples: each track has its own human, robot AND object motion
        for name, root, d in SAMPLE_TRACKS:
            sd = Path(root) / subj / obj_name / idx.replace("_h2r_", f"_{d}_")
            if not (sd / "qpos.pt").exists():
                continue
            q2 = torch.load(sd / "qpos.pt", weights_only=False).float()
            p2 = torch.load(sd / "obj_pose.pt", weights_only=False).float().numpy()
            m2 = torch.load(sd / f"{side}_mano.pt", weights_only=False).float()
            with torch.no_grad():
                lv2, _ = hand.get_meshes_from_q(q=q2, batch_mode=True)
            mats2, pts2 = [], []
            for v0, v in zip(base_v0, [v for v in lv2 if v.shape[1] >= 3]):
                v = v.cpu().numpy().astype(np.float64)
                R, t = kabsch(v0, v)  # relative to the base track's frame-0 link mesh (links are rigid)
                M = np.zeros((T, 4, 4)); M[:, :3, :3] = R; M[:, :3, 3] = t; M[:, 3, 3] = 1
                mats2.append(M.transpose(0, 2, 1).reshape(T, 16)); pts2.append(v[:, :: max(1, v.shape[1] // 200)])
            rp2 = np.concatenate(pts2, axis=1)
            with torch.no_grad():
                o = mm(betas=m2[:, 51:], global_orient=m2[:, 3:6], hand_pose=m2[:, 6:51], transl=m2[:, :3])
            mv2 = o.vertices.numpy()
            variants.append({"name": name, "manoV": b64(mv2, np.float32),
                             "objPose": b64(p2.transpose(0, 2, 1).reshape(T, 16), np.float32),
                             "wrist": b64(o.joints[:, 0].numpy(), np.float32),
                             "dH": [round(signed_min(mv2[i], p2[i]), 4) for i in range(T)],
                             "dR": [round(signed_min(rp2[i], p2[i]), 4) for i in range(T)],
                             "linkMats": b64(np.stack(mats2, 1), np.float32), "palm": b64(q2[:, :3].numpy(), np.float32)})
    center = obj_pose[:, :3, 3].mean(0)
    data = {
        "name": f"{subj}/{obj_name}/{idx}", "baseName": os.environ.get("BASE_NAME"), "T": T, "fps": FPS, "grasp": grasp, "side": side,
        "center": center.tolist(), "hc": H_CONTACT, "rc": R_CONTACT,
        "links": links, "linkMats": b64(np.stack(mats, 1), np.float32),  # [T, L, 16]
        "manoV": b64(mano_v, np.float32), "manoF": b64(np.asarray(mm.faces), np.uint32), "nManoV": mano_v.shape[1],
        "objV": b64(obj_v, np.float32), "objF": b64(obj_f, np.uint32),
        "objPose": b64(obj_pose.transpose(0, 2, 1).reshape(T, 16), np.float32),
        "wrist": b64(wrist, np.float32), "palm": b64(qpos[:, :3].numpy(), np.float32),
        "dH": d_h.round(4).tolist(), "dR": d_r.round(4).tolist(), "variants": variants,
    }
    print(f"{data['name']}: T={T} side={side} grasp={grasp} links={len(links)} kabsch_max_residual={max_res*1000:.3f} mm "
          f"| variants: {[v['name'] for v in variants]}", flush=True)
    return data


def main():
    root, obj_dir, mano_dir, template, out_dir = map(Path, sys.argv[1:6])
    out_dir.mkdir(parents=True, exist_ok=True)
    hand = get_e3m5_handmodel("cpu")
    html = template.read_text()
    for s in sys.argv[6:]:
        data = export(root / s, obj_dir, mano_dir, hand)
        out = out_dir / f"viz4d_{s.replace('/', '_')}.html"
        out.write_text(html.replace("/*__DATA__*/null", json.dumps(data)))
        print(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
