"""Role swap: turn a recorded human->robot handover into a robot->human one, in FORWARD time.

  robot giver     <- retargeted from the recorded human giver   (Shadow joint angles + palm pose, optimised)
  human receiver  <- retargeted from the recorded robot receiver (MANO pose, optimised)
  object          =  the recorded object trajectory, unchanged

Both retargeting problems are per-clip optimisations over all frames at once:
  follow     the source hand's wrist/palm pose through a fixed MANO-wrist <-> Shadow-palm offset (calibrated once by
             aligning the flat hands' knuckles) and its 5 fingertips (absolute positions, low weight)
  contact    while the SOURCE hand holds the object, each source fingertip that touches the surface becomes a target
             point on the object (object frame) for the matching target fingertip (high weight)
  no penetration of the object (object SDF grid), human-robot clearance (receiver vs. the new giver)
  priors     joint limits (sigmoid), smoothness (acceleration), MANO pose prior = this subject's own pose from the clip
             (its grasp pose while holding, its free-hand pose otherwise)
Left-hand clips are mirrored (x -> -x) so the robot giver is always the right Shadow; their output lives in the mirrored
world with object "<obj>_mirror" (mesh saved under <out>/object_model/) and a LEFT human receiver.
Output per clip: <out>/<subj>/<obj>/<idx>/{qpos.pt, right_mano.pt, obj_pose.pt, motion_info.yaml, role_swap.json}
  motion_info grasp_begin_frame_index = the RECEIVER's (human's) grasp frame.
usage (cwd = DexH2R/GraspAndMotionet): python role_swap.py <src_root> <obj_dir> <mano_np_dir> <sdf_dir> <out_root> seq ...
"""
import json, sys, time
from pathlib import Path

import numpy as np, open3d as o3d, torch, torch.nn.functional as F, trimesh
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle, rotation_6d_to_matrix, matrix_to_rotation_6d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "05_refine"))
sys.path.insert(0, str(Path.cwd()))
import refine_v2 as R2  # noqa: E402  (GridSDF, phases, charb)
from utils.e3m5_hand_model import get_e3m5_handmodel  # noqa: E402
import mano  # noqa: E402

TIPS_V = [745, 317, 444, 556, 673]                      # MANO fingertip vertices: thumb, index, middle, ring, little
R_TIPS = ["rh_thdistal", "rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal"]
R_KNUCKLES = ["rh_ffproximal", "rh_mfproximal", "rh_rfproximal", "rh_lfproximal"]
H_KNUCKLES = [1, 4, 10, 7]                              # MANO joints: index, middle, ring, little MCP
# hand-part correspondence for contact retargeting: MANO skinning joint(s) <-> Shadow link(s)
PARTS = [("palm", [0], ["rh_palm", "rh_lfmetacarpal", "rh_ffknuckle", "rh_mfknuckle", "rh_rfknuckle", "rh_lfknuckle"]),
         ("index1", [1], ["rh_ffproximal"]), ("index2", [2], ["rh_ffmiddle"]), ("index3", [3], ["rh_ffdistal"]),
         ("middle1", [4], ["rh_mfproximal"]), ("middle2", [5], ["rh_mfmiddle"]), ("middle3", [6], ["rh_mfdistal"]),
         ("little1", [7], ["rh_lfproximal"]), ("little2", [8], ["rh_lfmiddle"]), ("little3", [9], ["rh_lfdistal"]),
         ("ring1", [10], ["rh_rfproximal"]), ("ring2", [11], ["rh_rfmiddle"]), ("ring3", [12], ["rh_rfdistal"]),
         ("thumb1", [13], ["rh_thbase", "rh_thproximal"]), ("thumb2", [14], ["rh_thhub", "rh_thmiddle"]),
         ("thumb3", [15], ["rh_thdistal"])]
CONTACT = __import__("os").environ.get("CONTACT", "dense")   # dense = part-matched contact patches; tips = fingertips only
CFG = dict(iters=400, lr=3e-3, tip_touch_mm=15.0, clear_mm=5.0, touch_mm=5.0, kmax=24,
           wA=dict(follow_t=1.0, follow_r=0.3, tips=0.05, contact=3.0, pen=30.0, acc_t=0.05, acc_r=50.0, acc_q=20.0, rigid=0.5),
           wB=dict(follow_t=1.0, follow_r=0.3, tips=0.05, contact=3.0, pen=30.0, clear=1.0, prior=2.0,
                   acc_t=0.05, acc_r=50.0, acc_p=50.0))


def closest_np(mesh, p_obj):
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    sh = p_obj.shape
    c = rc.compute_closest_points(o3d.core.Tensor(p_obj.reshape(-1, 3).astype(np.float32)))["points"].numpy()
    return c.reshape(sh)


class Robot:
    """Differentiable Shadow FK helpers on top of the DexH2R hand model (palm frame = qpos[:, :6])."""

    def __init__(self, hand):
        self.h = hand
        names = list(hand.mesh_verts.keys())
        missing = [n for n in R_TIPS + ["rh_palm"] if n not in names]
        assert not missing, f"links not found: {missing}; have {names}"
        tip_local = {}
        for n in R_TIPS:  # fingertip = distal-mesh vertex farthest from the link origin (the joint)
            v = hand.mesh_verts[n].reshape(-1, 4)
            tip_local[n] = v[v[:, :3].norm(dim=-1).argmax()][None]
        self.tips = tip_local
        self.surf = {n: hand.mesh_verts[n].reshape(-1, 4)[::3] for n in names}
        # per-part surface points (denser) and, for the source side, the part label of every point in self.surf
        self.part_pts = []
        for _, _, links in PARTS:
            ls = [n for n in links if n in names]
            self.part_pts.append({n: hand.mesh_verts[n].reshape(-1, 4)[::2] for n in ls})
        lab = {n: k for k, (_, _, links) in enumerate(PARTS) for n in links}
        self.surf_label = torch.cat([torch.full((len(v),), lab.get(n, -1)) for n, v in self.surf.items()])
        self.palm_c = {"rh_palm": hand.mesh_verts["rh_palm"].reshape(-1, 4)[:, :3].mean(0, keepdim=True)}
        self.lo = hand.revolute_joints_q_lower.flatten()[2:]; self.hi = hand.revolute_joints_q_upper.flatten()[2:]

    def q(self, t, R, theta):  # -> [T,30] qpos (trans, axis-angle, WRJ2=WRJ1=0, 22 joints)
        T = len(t)
        return torch.cat([t, matrix_to_axis_angle(R), torch.zeros(T, 2), theta], 1)

    def cur(self, d):  # points of dict d using the kinematics of the last pts() call
        return self.h.transform_dict_items(d)

    def pts(self, q, d):
        return self.h.transform_dict_items(d, q)

    def knuckles_rest(self):
        """[4,3] knuckle positions in the palm frame for the flat hand (link origins of the proximal phalanges)."""
        q0 = torch.zeros(1, 30)
        self.h.update_kinematics(q0)
        return torch.stack([self.h.current_status[n].get_matrix()[0, :3, 3] for n in R_KNUCKLES]) * self.h.scale


def kabsch(Ps, Pm):
    """A, b with A @ Ps_k + b ~= Pm_k (both [n,3])."""
    cs, cm = Ps.mean(0), Pm.mean(0)
    U, _, Vt = np.linalg.svd((Ps - cs).T @ (Pm - cm))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    A = Vt.T @ D @ U.T
    return A, cm - A @ cs


S3 = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))     # world mirror x -> -x (left-hand clips)
FLIP = torch.tensor([1.0, -1.0, -1.0])              # axis-angle of a mirrored rotation (about x-mirror): (x, -y, -z)


def mirrored_mesh(mesh):
    m = mesh.copy(); m.vertices = np.asarray(mesh.vertices) * np.array([-1.0, 1.0, 1.0]); m.invert()  # keep normals outward
    return m


def run(seq, obj_dir, mano_dir, sdf_dir, out_root, robot, mm1):
    """mm1: {side: batch-1 MANO}. Left-hand clips are mirrored (x -> -x): the human giver becomes a right hand (so the
    robot giver is the right Shadow), the recorded robot becomes a mirrored (left) Shadow, so the human receiver is a
    LEFT hand; the object mesh / trajectory are mirrored and saved as '<obj>_mirror'."""
    t0 = time.time()
    subj, obj_name, idx = seq.parts[-3:]
    side = "left" if (seq / "left_mano.pt").exists() else "right"
    mir = side == "left"
    ld = lambda f: torch.load(seq / f, weights_only=False)  # noqa: E731
    q_src, mp_src, op = ld("qpos.pt").float(), ld(f"{side}_mano.pt").float(), ld("obj_pose.pt").float()
    g = int((seq / "motion_info.yaml").read_text().split(":")[1]); T = len(op)
    mesh = trimesh.load(obj_dir / f"{obj_name}.obj", force="mesh")
    out_obj = obj_name + ("_mirror" if mir else "")
    if mir:
        mesh = mirrored_mesh(mesh)
        op = op.clone(); op[:, :3, :3] = S3 @ op[:, :3, :3] @ S3; op[:, :3, 3] = op[:, :3, 3] @ S3
        od = out_root / "object_model"; od.mkdir(parents=True, exist_ok=True)
        if not (od / f"{out_obj}.obj").exists():
            mesh.export(od / f"{out_obj}.obj")
    sdf = R2.GridSDF(mesh, sdf_dir)
    Ro, to = op[:, :3, :3], op[:, :3, 3]
    to_obj = lambda p: torch.einsum("tni,tij->tnj", p - to[:, None], Ro)  # noqa: E731

    def mano_T(s):
        m = mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=T, flat_hand_mean=True)
        for p_ in m.parameters():
            p_.requires_grad_(False)
        return m
    mm = mano_T("right")                     # source human (giver) as a right hand (mirrored if needed)
    side_recv = side                         # receiver keeps the clip's original hand side (mirrored world if left)
    mmB = mm if side_recv == "right" else mano_T("left")
    betas = mp_src[:, 51:].mean(0, keepdim=True).expand(T, -1)
    fwd = lambda tr, ori, pose: mm(betas=betas, global_orient=ori, hand_pose=pose, transl=tr)  # noqa: E731
    fwdB = lambda tr, ori, pose: mmB(betas=betas, global_orient=ori, hand_pose=pose, transl=tr)  # noqa: E731

    # ---- source quantities (in the possibly mirrored world)
    with torch.no_grad():
        mirror_err_mm = 0.0
        if mir:  # left human -> mirrored right human: flip axis-angles, match the root joint, check vertices
            oL = mano_T("left")(betas=betas, global_orient=mp_src[:, 3:6], hand_pose=mp_src[:, 6:51], transl=mp_src[:, :3])
            orient, pose = mp_src[:, 3:6] * FLIP, (mp_src[:, 6:51].reshape(T, 15, 3) * FLIP).reshape(T, 45)
            o0 = fwd(torch.zeros(T, 3), orient, pose)
            tr = oL.joints[:, 0] @ S3 - o0.joints[:, 0]
            o = fwd(tr, orient, pose)
            mirror_err_mm = float((o.vertices - oL.vertices @ S3).norm(dim=-1).mean() * 1000)
            hA_orient = orient
        else:
            o = fwd(mp_src[:, :3], mp_src[:, 3:6], mp_src[:, 6:51]); hA_orient = mp_src[:, 3:6]
        hv_src, J0_src = o.vertices, o.joints[:, 0]
        htip_src = hv_src[:, TIPS_V]
        Rh_src = axis_angle_to_matrix(hA_orient)
        Rr_src, tr_src = axis_angle_to_matrix(q_src[:, 3:6]), q_src[:, :3]
        rtip_src = robot.pts(q_src, robot.tips)
        rsurf_src = robot.pts(q_src, robot.surf)
        if mir:  # the recorded robot in the mirrored world (a left Shadow): points mirrored, palm frame S R S
            rtip_src, rsurf_src = rtip_src @ S3, rsurf_src @ S3
            Rr_src, tr_src = S3 @ Rr_src @ S3, tr_src @ S3
        dh = sdf(to_obj(hv_src)).min(1).values.numpy() * 1000
        dr = sdf(to_obj(rsurf_src)).min(1).values.numpy() * 1000
        o_rest = mm1["right"](betas=betas[:1], global_orient=torch.zeros(1, 3), hand_pose=torch.zeros(1, 45), transl=torch.zeros(1, 3))
        J0_rest = o_rest.joints[0, 0]
        J0_restB = mm1[side_recv](betas=betas[:1], global_orient=torch.zeros(1, 3), hand_pose=torch.zeros(1, 45),
                                  transl=torch.zeros(1, 3)).joints[0, 0]
    h_on, rel, r_on = R2.phases(dh, dr, g, T)
    w_h = R2.ramp_weights(T, h_on, rel, 3)          # source human holds -> new robot giver holds
    w_r = R2.ramp_weights(T, r_on, T, 3)            # source robot holds -> new human receiver holds

    # ---- calibration: MANO wrist frame <-> Shadow palm frame (flat right hands, knuckles); mirrored for a left receiver
    km = (o_rest.joints[0, H_KNUCKLES] - J0_rest).numpy()
    ks = robot.knuckles_rest().numpy()
    A_np, b_np = kabsch(ks, km)                     # A s + b = m  (s in palm frame, m in wrist frame)
    A, b = torch.tensor(A_np, dtype=torch.float32), torch.tensor(b_np, dtype=torch.float32)
    AB, bB = (S3 @ A @ S3, b @ S3) if mir else (A, b)
    calib_mm = float(np.linalg.norm(ks @ A_np.T + b_np - km, axis=1).mean() * 1000)

    # contact targets on the object (object frame): source fingertips that touch while the source hand holds
    def targets(tips_world, w):
        loc = to_obj(tips_world)
        d = sdf(loc).numpy() * 1000
        c = torch.tensor(closest_np(mesh, loc.numpy()), dtype=torch.float32)
        m = torch.tensor((d < CFG["tip_touch_mm"]) & (w.numpy()[:, None] > 0), dtype=torch.float32) * w[:, None]
        return c, m

    tgtA, mA = targets(htip_src, w_h)
    tgtB, mB = targets(rtip_src, w_r)
    # ---- dense, part-matched contacts (object frame): every source-hand point within touch_mm of the surface while
    # the source hand holds -> its closest surface point, labelled by hand part (palm, 3 phalanges x 5 fingers)
    rng = np.random.default_rng(0)

    def dense_contacts(src_world, labels, w):
        loc = to_obj(src_world)
        d = sdf(loc).numpy() * 1000
        C = torch.zeros(len(PARTS), T, CFG["kmax"], 3); M = torch.zeros(len(PARTS), T, CFG["kmax"])
        for t in np.where(w.numpy() > 0)[0]:
            idx = np.where(d[t] < CFG["touch_mm"])[0]
            if len(idx) == 0:
                continue
            cl = closest_np(mesh, loc[t, idx].numpy())
            for k in range(len(PARTS)):
                sel = np.where(labels[idx] == k)[0]
                if len(sel) > CFG["kmax"]:
                    sel = rng.choice(sel, CFG["kmax"], replace=False)
                C[k, t, :len(sel)] = torch.tensor(cl[sel]); M[k, t, :len(sel)] = float(w[t])
        return C, M

    def part_contact(parts_world, C, M, reduce=True):
        """mean squared distance (mm^2) from each source contact point to the matching part of the target hand"""
        tot, n, ds = 0.0, 0.0, []
        for k, P in enumerate(parts_world):
            if M[k].sum() == 0 or P is None:
                continue
            dd = torch.cdist(C[k], to_obj(P)).min(-1).values * 1000          # [T,kmax]
            tot = tot + (dd ** 2 * M[k]).sum(); n += float(M[k].sum())
            ds.append(dd[M[k] > 0])
        if reduce:
            return tot / max(n, 1.0)
        return torch.cat(ds) if ds else torch.zeros(0)

    lab_h = mm.lbs_weights.argmax(1).numpy()                                   # MANO vertex -> skinning joint
    j2p = {j: k for k, (_, js, _) in enumerate(PARTS) for j in js}
    lab_h = np.array([j2p[j] for j in lab_h])
    hparts = [np.where(lab_h == k)[0] for k in range(len(PARTS))]
    CA, MA = dense_contacts(hv_src, lab_h, w_h)                                # human giver contacts -> robot giver
    CB, MB = dense_contacts(rsurf_src, robot.surf_label.numpy(), w_r)           # robot receiver contacts -> human receiver
    hold_A, hold_B = w_h.clone(), w_r.clone()
    acc = lambda x: x[2:] - 2 * x[1:-1] + x[:-2]  # noqa: E731
    topk_pen = lambda d_mm: (lambda pen: pen.topk(min(32, pen.shape[1]), 1).values.mean(1) + 0.1 * pen.mean(1))(F.relu(-d_mm) ** 2)  # noqa: E731

    # ================= A) human giver -> robot giver
    R_init = Rh_src @ A; t_init = J0_src + torch.einsum("tij,j->ti", Rh_src, b)
    pa_t = t_init.clone().requires_grad_(True)
    pa_r = matrix_to_rotation_6d(R_init).clone().requires_grad_(True)
    th0 = torch.logit(((torch.zeros(T, 22) + 0.3 * (robot.lo + robot.hi) - robot.lo) / (robot.hi - robot.lo)).clamp(0.05, 0.95))
    pa_q = th0.clone().requires_grad_(True)
    W = CFG["wA"]

    def lossA():
        R = rotation_6d_to_matrix(pa_r); th = robot.lo + (robot.hi - robot.lo) * torch.sigmoid(pa_q)
        q = robot.q(pa_t, R, th)
        surf = robot.pts(q, robot.surf); tips = robot.cur(robot.tips)
        parts = [robot.cur(d) if d else None for d in robot.part_pts] if CONTACT == "dense" else None
        L = {"follow_t": ((pa_t - t_init) * 1000).pow(2).sum(-1).mean() / 100,
             "follow_r": (R - R_init).pow(2).sum((-1, -2)).mean() * 100,
             "tips": (((tips - htip_src) * 1000).pow(2).sum(-1).mean(-1) * (1 - 0.8 * hold_A)).mean() / 100,
             "contact": part_contact(parts, CA, MA) if CONTACT == "dense" else (((to_obj(tips) - tgtA) * 1000).pow(2).sum(-1) * mA).sum() / mA.sum().clamp(min=1),
             "pen": topk_pen(sdf(to_obj(surf)) * 1000).mean(),
             "acc_t": (acc(pa_t) * 1000).pow(2).sum(-1).mean(), "acc_r": acc(pa_r).pow(2).sum(-1).mean(),
             "acc_q": acc(th).pow(2).sum(-1).mean()}
        rel_o = torch.einsum("tji,tj->ti", R, to - pa_t) * 1000  # object position in the palm frame (mm)
        mh = (w_h[1:] > 0) & (w_h[:-1] > 0)
        L["rigid"] = R2.charb((rel_o[1:] - rel_o[:-1]).norm(dim=-1), 2.0)[mh].mean() if mh.any() else pa_t.sum() * 0
        return L, q, surf

    def optimise(lossf, params, W):
        opt = torch.optim.Adam(params, lr=CFG["lr"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG["iters"], eta_min=CFG["lr"] * 0.05)
        for it in range(CFG["iters"]):
            L = lossf()[0]
            loss = sum(W[k] * v for k, v in L.items())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            return lossf()

    LA, qA, surfA = optimise(lossA, [pa_t, pa_r, pa_q], W)
    surfA = surfA.detach(); qA = qA.detach()

    # ================= B) robot receiver -> human receiver
    Rb_init = Rr_src @ AB.T                             # wrist frame from palm frame
    J0_tgt = tr_src - torch.einsum("tij,j->ti", Rb_init, bB)
    hold_pose = mp_src[h_on:rel, 6:51].mean(0) if rel > h_on else mp_src[:, 6:51].mean(0)
    free_pose = mp_src[:max(h_on, 1), 6:51].mean(0)
    pose_ref = torch.where((w_r > 0)[:, None], hold_pose[None], free_pose[None])
    pb_o = matrix_to_rotation_6d(Rb_init).clone().requires_grad_(True)
    pb_t = (J0_tgt - J0_restB).clone().requires_grad_(True)
    pb_p = pose_ref.clone().requires_grad_(True)
    near = torch.tensor([torch.cdist(rtip_src[i], surfA[i]).min() < 0.05 for i in range(T)])
    W = CFG["wB"]

    def lossB():
        Rw = rotation_6d_to_matrix(pb_o)
        o = fwdB(pb_t, matrix_to_axis_angle(Rw), pb_p)
        hv, J0 = o.vertices, o.joints[:, 0]
        L = {"follow_t": ((J0 - J0_tgt) * 1000).pow(2).sum(-1).mean() / 100,
             "follow_r": (Rw - Rb_init).pow(2).sum((-1, -2)).mean() * 100,
             "tips": (((hv[:, TIPS_V] - rtip_src) * 1000).pow(2).sum(-1).mean(-1) * (1 - 0.8 * hold_B)).mean() / 100,
             "contact": part_contact([hv[:, i] if len(i) else None for i in hparts], CB, MB) if CONTACT == "dense" else (((to_obj(hv[:, TIPS_V]) - tgtB) * 1000).pow(2).sum(-1) * mB).sum() / mB.sum().clamp(min=1),
             "pen": topk_pen(sdf(to_obj(hv)) * 1000).mean(),
             "prior": (pb_p - pose_ref).pow(2).sum(-1).mean(),
             "acc_t": (acc(J0) * 1000).pow(2).sum(-1).mean(), "acc_r": acc(pb_o).pow(2).sum(-1).mean(),
             "acc_p": acc(pb_p).pow(2).sum(-1).mean()}
        if near.any():
            dd = torch.cdist(hv[near] * 1000, surfA[near][:, ::2] * 1000).min(-1).values
            L["clear"] = (F.relu(CFG["clear_mm"] - dd) ** 2).mean()
        else:
            L["clear"] = pb_t.sum() * 0
        return L, o, hv

    LB, oB, hvB = optimise(lossB, [pb_o, pb_t, pb_p], W)

    # ---- save (DexH2R format) + metrics
    with torch.no_grad():
        mp = torch.zeros(T, 61)
        mp[:, :3] = pb_t; mp[:, 3:6] = matrix_to_axis_angle(rotation_6d_to_matrix(pb_o)); mp[:, 6:51] = pb_p; mp[:, 51:] = betas
        dR_new = sdf(to_obj(surfA)).min(1).values.numpy() * 1000
        dH_new = sdf(to_obj(hvB)).min(1).values.numpy() * 1000
        hr = np.array([float(torch.cdist(hvB[i], surfA[i][::2]).min()) for i in range(T)]) * 1000
        tipA = (robot.pts(qA, robot.tips) - htip_src).norm(dim=-1).mean().item() * 1000
        tipB = (hvB[:, TIPS_V] - rtip_src).norm(dim=-1).mean().item() * 1000
    with torch.no_grad():  # contact-location agreement: source contact points -> matching part of the new hand
        robot.pts(qA, robot.surf)
        dA = part_contact([robot.cur(d) if d else None for d in robot.part_pts], CA, MA, reduce=False).numpy()
        dB = part_contact([hvB[:, i] if len(i) else None for i in hparts], CB, MB, reduce=False).numpy()
    cm = lambda d: {"n_points": int(len(d)), "mean_mm": round(float(d.mean()), 2) if len(d) else None,  # noqa: E731
                    "median_mm": round(float(np.median(d)), 2) if len(d) else None,
                    "within_5mm": round(float((d < 5).mean()), 3) if len(d) else None,
                    "within_10mm": round(float((d < 10).mean()), 3) if len(d) else None}
    contact_match = {"robot_giver": cm(dA), "human_receiver": cm(dB), "mode": CONTACT}
    out = out_root / subj / out_obj / idx; out.mkdir(parents=True, exist_ok=True)
    torch.save(qA.float(), out / "qpos.pt"); torch.save(mp.float(), out / f"{side_recv}_mano.pt"); torch.save(op, out / "obj_pose.pt")
    (out / "motion_info.yaml").write_text(f"grasp_begin_frame_index: {r_on}\n")
    held = np.zeros(T, bool); held[h_on:rel] |= dR_new[h_on:rel] < 5; held[r_on:] |= dH_new[r_on:] < 5
    span = np.zeros(T, bool); span[h_on:] = True
    rec = {"seq": f"{subj}/{out_obj}/{idx}", "src_seq": f"{subj}/{obj_name}/{idx}", "mirrored": mir,
           "receiver_side": side_recv, "mirror_err_mm": round(mirror_err_mm, 3), "T": T, "phases_src": {"h_on": h_on, "rel": rel, "r_on": r_on},
           "calib_knuckle_mm": round(calib_mm, 2),
           "robot_giver": {"pen_p90_mm": float(np.percentile(np.clip(-dR_new, 0, None), 90)),
                           "contact_frac_in_hold": float((dR_new[h_on:rel] < 5).mean()) if rel > h_on else None,
                           "tip_err_vs_human_mm": round(tipA, 1)},
           "human_receiver": {"pen_p90_mm": float(np.percentile(np.clip(-dH_new, 0, None), 90)),
                              "contact_frac_in_hold": float((dH_new[r_on:] < 5).mean()) if T > r_on else None,
                              "tip_err_vs_robot_mm": round(tipB, 1)},
           "object_supported_frac": float(held[span].mean()) if span.any() else None,
           "hr_clash_frames_5mm": int((hr < 5).sum()), "hr_min_mm": float(hr.min()),
           "final_A": {k: round(float(v), 3) for k, v in LA.items()}, "final_B": {k: round(float(v), 3) for k, v in LB.items()},
           "contact_match": contact_match, "sec": round(time.time() - t0, 1)}
    json.dump(rec, open(out / "role_swap.json", "w"), indent=1)
    return rec


def main():
    src, obj_dir, mano_dir, sdf_dir, out_root = map(Path, sys.argv[1:6])
    torch.set_num_threads(int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", 4)))
    robot = Robot(get_e3m5_handmodel("cpu"))
    mm1 = {s: mano.load(model_path=str(mano_dir / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1, flat_hand_mean=True)
           for s in ("left", "right")}
    for s in sys.argv[6:]:
        if (out_root / s / "role_swap.json").exists():
            continue
        try:
            r = run(src / s, obj_dir, mano_dir, sdf_dir, out_root, robot, mm1)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"{s}: FAILED {e!r}", flush=True); continue
        print(f"{s:36s} {r['sec']:5.0f}s | robot giver pen p90 {r['robot_giver']['pen_p90_mm']:.1f} mm, hold contact "
              f"{r['robot_giver']['contact_frac_in_hold']} | human recv pen p90 {r['human_receiver']['pen_p90_mm']:.1f} mm, "
              f"hold contact {r['human_receiver']['contact_frac_in_hold']} | supported {r['object_supported_frac']:.2f} "
              f"| clash {r['hr_clash_frames_5mm']} | contact match (median mm, within 5 mm) giver {r['contact_match']['robot_giver']['median_mm']} / {r['contact_match']['robot_giver']['within_5mm']}, "
              f"receiver {r['contact_match']['human_receiver']['median_mm']} / {r['contact_match']['human_receiver']['within_5mm']}", flush=True)


if __name__ == "__main__":
    main()
