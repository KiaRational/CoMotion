"""Differentiable geometry + physics terms for the parameter-only representation.

The diffusion state holds only *parameters* (MANO root / orientation / 15 finger rotations, Shadow palm pose + 22 joint
angles, object pose, 2 contact flags). Everything geometric is derived here, so it cannot disagree with the parameters
(the v0 models generated joints and rotations separately and they drifted 6-18 cm apart):
  * MANO vertices / 21 joints (16 + 5 tips) in the canonical frame   (mano lbs, rotation matrices, any batch)
  * Shadow surface points and the 6 keypoints used by preprocessing     (pytorch_kinematics FK of the DexH2R model)
  * object signed distance of any point                                (per-object SDF grid, trilinear, batched)
Losses (all metres -> mm or cm as noted):
  pen      hand / robot points inside the object (mm^2, deepest-k mean)
  contact  a hand that holds the object in the ground truth must touch it (mm^2 beyond 5 mm, the contact-flag threshold)
  clear    human vs robot interpenetration proxy: points closer than 5 mm (mm^2), only where the hands are near
  geo      derived joints / keypoints vs ground truth (cm^2)
  dist     signed distance of derived joints / keypoints vs ground truth distance features (cm^2, near the object)
"""
import os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.transforms import rotation_6d_to_matrix  # noqa: F401  (first-two-columns convention handled below)

TIPS_V = [745, 317, 444, 556, 673]
R_KP = ["rh_palm", "rh_thdistal", "rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal"]


def r6(d):  # [...,6] first two COLUMNS (preprocess.rot6d) -> [...,3,3]
    a, b = d[..., :3], d[..., 3:]
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


class ParamLayout:
    """Columns of the 303-D v2 features that form the parameter-only state (D = 141)."""

    def __init__(self, L):
        rng = lambda k: list(range(*L[k]))  # noqa: E731
        self.cols = rng("h_root") + rng("h_rot") + rng("h_pose") + rng("r_pos") + rng("r_rot") + rng("r_joints") + \
            rng("o_pos") + rng("o_rot") + rng("contact")
        self.D = len(self.cols)
        off, self._s = 0, {}
        for k in ("h_root", "h_rot", "h_pose", "r_pos", "r_rot", "r_joints", "o_pos", "o_rot", "contact"):
            n = L[k][1] - L[k][0]; self._s[k] = slice(off, off + n); off += n
        self.full = L                                                     # full-layout slices (ground-truth derived features)
        self.L = {k: (v.start, v.stop) for k, v in self._s.items()}       # param-layout slices
        self.human = [i for k in ("h_root", "h_rot", "h_pose") for i in range(*self.L[k])] + [self.L["contact"][0]]
        self.robot = [i for k in ("r_pos", "r_rot", "r_joints") for i in range(*self.L[k])] + [self.L["contact"][0] + 1]
        self.object = [i for k in ("o_pos", "o_rot") for i in range(*self.L[k])]

    def s(self, k):
        return self._s[k]

    def stream_mask(self, streams, shape, device):
        m = torch.zeros(shape[-1], device=device)
        for s in streams:
            m[getattr(self, s)] = 1.0
        return m.expand(shape)


class SDFBank:
    """All object SDF grids as one tensor [N,1,G,G,G] (object frame, axis-aligned box lo..hi)."""

    def __init__(self, f, device):
        z = np.load(f)
        self.vol = torch.tensor(z["vol"], device=device)[:, None]          # [N,1,G,G,G] index order (z,y,x) for grid_sample
        self.lo = torch.tensor(z["lo"], device=device); self.hi = torch.tensor(z["hi"], device=device)

    def __call__(self, oid, p):
        """oid [B] long, p [B,N,3] object-frame points -> signed distance [B,N] (outside the box: + distance to box)"""
        lo, hi = self.lo[oid][:, None], self.hi[oid][:, None]
        pc = torch.max(torch.min(p, hi), lo)
        g = (2 * (pc - lo) / (hi - lo) - 1)[:, :, None, None]               # [B,N,1,1,3] (x,y,z)
        d = F.grid_sample(self.vol[oid], g, align_corners=True, padding_mode="border")[:, 0, :, 0, 0]
        return d + (p - pc).norm(dim=-1)


class Kinematics:
    def __init__(self, mano_dir, dexh2r_repo, device, n_hand=128, n_robot=256):
        import mano
        cwd = os.getcwd(); os.chdir(dexh2r_repo); sys.path.insert(0, str(dexh2r_repo))
        from utils.e3m5_hand_model import get_e3m5_handmodel
        _tl = torch.load  # the repo assets were saved on CUDA: map them to the device in use
        torch.load = lambda *a_, **k_: _tl(*a_, **{"map_location": device, **k_})
        try:
            self.hand = get_e3m5_handmodel(device)
        finally:
            torch.load = _tl
        os.chdir(cwd)
        self.dev = device
        self.mano = {s: mano.load(model_path=str(Path(mano_dir) / f"MANO_{s.upper()}.pkl"), num_pca_comps=45, batch_size=1,
                                  flat_hand_mean=True).to(device) for s in ("right", "left")}
        for m in self.mano.values():
            for p in m.parameters():
                p.requires_grad_(False)
        g = torch.Generator().manual_seed(0)
        self.hsub = torch.randperm(778, generator=g)[:n_hand].to(device)            # MANO vertex subset for physics
        names = list(self.hand.mesh_verts.keys())
        allv = {n: self.hand.mesh_verts[n].reshape(-1, 4) for n in names}
        tot = sum(len(v) for v in allv.values()); step = max(1, tot // n_robot)
        self.rsurf = {n: v[::step] for n, v in allv.items()}
        self.rkp = {n: allv[n].mean(0, keepdim=True) for n in R_KP}                 # link-mesh centroids (as preprocess), homogeneous

    # ---- human
    def human(self, P, betas, side):
        """P [B,L,D] de-normalised param state; betas [B,10]; side [B] (0 = right, 1 = left)
        -> verts [B,L,778,3], joints [B,L,21,3] in the canonical frame."""
        lay = self.lay
        B, L = P.shape[:2]
        Rg = r6(P[..., lay.s("h_rot")])                                            # [B,L,3,3]
        Rp = r6(P[..., lay.s("h_pose")].reshape(B, L, 15, 6))                       # [B,L,15,3,3]
        from mano.lbs import lbs
        eye = torch.eye(3, device=P.device).expand(B, L, 1, 3, 3)
        full = torch.cat([eye, Rp], 2).reshape(B * L, 16, 3, 3)                     # root rotation applied below
        bt = betas[:, None].expand(B, L, -1).reshape(B * L, -1)
        V = torch.zeros(B * L, 778, 3, device=P.device); J = torch.zeros(B * L, 16, 3, device=P.device)
        sd = side[:, None].expand(B, L).reshape(-1)
        for sv, name in ((0, "right"), (1, "left")):                                # dataset: side 0 = right, 1 = left
            m = sd == sv
            if m.any():
                mm = self.mano[name]
                v, j = lbs(bt[m], full[m], mm.v_template, mm.shapedirs, mm.posedirs, mm.J_regressor, mm.parents,
                           mm.lbs_weights, pose2rot=False, dtype=P.dtype)
                V[m], J[m] = v, j
        V, J = V.reshape(B, L, 778, 3), J.reshape(B, L, 16, 3)
        J = torch.cat([J, V[:, :, TIPS_V]], 2)
        J0 = J[:, :, :1]
        root = P[..., lay.s("h_root")][:, :, None]
        V = torch.einsum("blij,blnj->blni", Rg, V - J0) + root
        J = torch.einsum("blij,blnj->blni", Rg, J - J0) + root
        return V, J

    # ---- robot
    def robot(self, P):
        """-> surface points [B,L,Nr,3], keypoints [B,L,6,3] (canonical frame)"""
        lay = self.lay
        B, L = P.shape[:2]
        from pytorch3d.transforms import matrix_to_axis_angle
        R = r6(P[..., lay.s("r_rot")]).reshape(-1, 3, 3)
        q = torch.cat([P[..., lay.s("r_pos")].reshape(-1, 3), matrix_to_axis_angle(R),
                       torch.zeros(B * L, 2, device=P.device), P[..., lay.s("r_joints")].reshape(-1, 22)], 1)
        surf = self.hand.transform_dict_items(self.rsurf, q)
        kp = self.hand.transform_dict_items(self.rkp)
        return surf.reshape(B, L, -1, 3), kp.reshape(B, L, 6, 3)

    def to_obj(self, P, pts):
        """canonical points [B,L,N,3] -> object frame"""
        lay = self.lay
        Ro = r6(P[..., lay.s("o_rot")]); o = P[..., lay.s("o_pos")]
        return torch.einsum("blji,blnj->blni", Ro, pts - o[:, :, None])


def physics_losses(kin, sdf, P, X0full, b, mask, w_t):
    """P: predicted de-normalised param state [B,L,D]; X0full: ground-truth de-normalised 303-D features [B,L,303];
    b: batch (betas, side, obj_id); mask [B,L]; w_t [B] per-sample weight (low noise -> 1). Returns dict of losses."""
    lay = kin.lay
    F_ = lay.full
    B, L = P.shape[:2]
    oid = b["obj_id"]
    V, J = kin.human(P, b["betas"], b["side"])
    RS, RK = kin.robot(P)
    hv = V[:, :, kin.hsub]
    sdf_b = lambda pts: sdf(oid, kin.to_obj(P, pts).reshape(B, -1, 3)).reshape(B, L, -1)  # noqa: E731
    dH, dR = sdf_b(hv), sdf_b(RS)                                           # metres
    dJ, dK = sdf_b(J), sdf_b(RK)
    m = mask * w_t[:, None]
    nm = m.sum().clamp(min=1)
    out = {}
    pen = lambda d: (F.relu(-d) * 1000) ** 2  # noqa: E731
    topk = lambda x: x.topk(min(16, x.shape[-1]), -1).values.mean(-1)  # noqa: E731
    out["pen"] = ((topk(pen(dH)) + topk(pen(dR))) * m).sum() / nm
    c = X0full[..., F_["contact"][0]:F_["contact"][1]]                       # GT contact flags [B,L,2]
    touch = lambda d: (F.relu(d.min(-1).values * 1000 - 5.0)) ** 2  # noqa: E731  (same 5 mm as the contact flags)
    out["contact"] = ((touch(dH) * c[..., 0] + touch(dR) * c[..., 1]) * m).sum() / (((c[..., 0] + c[..., 1]) * m).sum().clamp(min=1))
    with torch.no_grad():  # monitors (not optimised): gap while holding (hovering) and deepest penetration (sinking), mm
        gH, gR = dH.min(-1).values.clamp(min=0) * 1000, dR.min(-1).values.clamp(min=0) * 1000
        hm = mask * c[..., 0]; rm = mask * c[..., 1]
        out["m_gap_h_mm"] = (gH * hm).sum() / hm.sum().clamp(min=1)
        out["m_gap_r_mm"] = (gR * rm).sum() / rm.sum().clamp(min=1)
        out["m_pen_h_mm"] = ((-dH.min(-1).values).clamp(min=0) * 1000 * mask).sum() / mask.sum().clamp(min=1)
        out["m_pen_r_mm"] = ((-dR.min(-1).values).clamp(min=0) * 1000 * mask).sum() / mask.sum().clamp(min=1)
    # geometry vs ground truth (cm^2)
    Jg = X0full[..., F_["h_joints"][0]:F_["h_joints"][1]].reshape(B, L, 21, 3)
    Kg = X0full[..., F_["r_kp"][0]:F_["r_kp"][1]].reshape(B, L, 6, 3)
    out["geo"] = ((((J - Jg) * 100) ** 2).sum(-1).mean(-1) + (((RK - Kg) * 100) ** 2).sum(-1).mean(-1)) * mask
    out["geo"] = out["geo"].sum() / mask.sum().clamp(min=1)
    # distances to the object vs the ground-truth distance features (only within 10 cm)
    dJg = X0full[..., F_["h_sd"][0]:F_["h_sd"][1]].reshape(B, L, 21, 3).norm(dim=-1)
    dKg = X0full[..., F_["r_sd"][0]:F_["r_sd"][1]].reshape(B, L, 6, 3).norm(dim=-1)
    nearJ, nearK = (dJg < 0.10).float(), (dKg < 0.10).float()
    dd = ((((dJ - dJg) * 100) ** 2 * nearJ).sum(-1) + (((dK - dKg) * 100) ** 2 * nearK).sum(-1)) / (nearJ.sum(-1) + nearK.sum(-1)).clamp(min=1)
    out["dist"] = (dd * m).sum() / nm
    # human-robot distance map (InterGen-style): 21 joints x 6 robot keypoints, pairs within 30 cm in the ground truth (cm)
    Dp, Dg = torch.cdist(J.flatten(0, 1), RK.flatten(0, 1)), torch.cdist(Jg.flatten(0, 1), Kg.flatten(0, 1))
    wd = (Dg < 0.3).float() * mask.reshape(-1)[:, None, None]
    out["dm"] = ((Dp - Dg).abs() * wd).sum() * 100 / wd.sum().clamp(min=1)
    # human-robot clearance where the hands are near in the ground truth (wrist-palm < 15 cm)
    near = ((Jg[:, :, 0] - Kg[:, :, 0]).norm(dim=-1) < 0.15) & (mask > 0)
    if near.any():
        a, r = hv[near][:, ::2], RS[near][:, ::2]
        dmin = torch.cdist(a, r).min(-1).values * 1000
        out["clear"] = ((F.relu(5.0 - dmin) ** 2).mean(-1) * w_t[:, None].expand(B, L)[near]).mean()
    else:
        out["clear"] = P.sum() * 0
    return out, {"V": V, "J": J, "RS": RS, "RK": RK}


def make_projector(kin, sdf, b, mean, std, mask, iters=30, lr=1e-2, w_phys=1e-2, hand_only=False, w_rest=0.0):
    """Physics projection of a normalised param-state estimate x0 (PhysDiff-style, but by optimisation instead of a
    simulator): minimise  w_phys * (penetration + holding-hand gap + human-robot clearance)  [mm^2]
    + ||x - x0||^2 (stay on the model's estimate). Contact uses the model's OWN predicted contact flags."""
    lay = kin.lay
    cs = lay.s("contact")
    oid, betas, side = b["obj_id"], b["betas"], b["side"]
    m = mask

    def project(x0):
        z = x0.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(iters):
            P = z * std + mean
            B, L = P.shape[:2]
            Pc = obj_detached(P, lay) if hand_only else P
            V, J = kin.human(P, betas, side); RS, RK = kin.robot(P)
            hv = V[:, :, kin.hsub]
            dH = sdf(oid, kin.to_obj(Pc, hv).reshape(B, -1, 3)).reshape(B, L, -1)
            dR = sdf(oid, kin.to_obj(Pc, RS).reshape(B, -1, 3)).reshape(B, L, -1)
            c = (P[..., cs].detach() > 0.5).float()
            pen = (F.relu(-dH) * 1000).pow(2).topk(16, -1).values.mean(-1) + (F.relu(-dR) * 1000).pow(2).topk(16, -1).values.mean(-1)
            gap = F.relu(dH.min(-1).values * 1000 - 5.0).pow(2) * c[..., 0] + F.relu(dR.min(-1).values * 1000 - 5.0).pow(2) * c[..., 1]
            near = ((J[:, :, 0] - RK[:, :, 0]).norm(dim=-1).detach() < 0.15) & (m > 0)
            clear = torch.zeros_like(pen)
            if near.any():
                dmin = torch.cdist(hv[near][:, ::2], RS[near][:, ::2]).min(-1).values * 1000
                clear = clear.index_put((near.nonzero(as_tuple=True)), F.relu(5.0 - dmin).pow(2).mean(-1))
            if w_rest > 0:
                free = ((dH.min(-1).values > 0.005) & (dR.min(-1).values > 0.005)).float().detach()
                clear = clear + w_rest * rest_cost(kin, P, free, m)
            phys = ((pen + gap + clear) * m).sum() / m.sum().clamp(min=1)
            close = (((z - x0) ** 2).sum(-1) * m).sum() / m.sum().clamp(min=1)
            loss = w_phys * phys + close
            opt.zero_grad(); loss.backward(); opt.step()
        return z.detach()
    return project


# ------------------------------------------------------------------ phase-aware interaction guidance
ROBOT_THUMB = ("rh_thdistal", "rh_thmiddle")
ROBOT_FINGERS = tuple(f"rh_{f}{p}" for f in ("ff", "mf", "rf", "lf") for p in ("distal", "middle"))


def grip_regions(kin, radius=0.015):
    """Vertex / surface-point index sets for opposition: (human thumb pad, human finger pads, robot thumb, robot fingers).
    Human pads = MANO vertices within `radius` of each fingertip vertex in the template (same topology both sides)."""
    if getattr(kin, "_grip", None) is None:
        vt = kin.mano["right"].v_template
        d = torch.cdist(vt[TIPS_V], vt)                                          # [5,778]
        pads = [(d[i] < radius).nonzero()[:, 0] for i in range(5)]
        h_thumb, h_fing = pads[0], torch.cat(pads[1:]).unique()
        idx, off = {}, 0
        for n, v in kin.rsurf.items():
            idx[n] = torch.arange(off, off + len(v), device=vt.device); off += len(v)
        pick = lambda names: torch.cat([idx[n] for n in names if n in idx and len(idx[n])])  # noqa: E731
        kin._grip = (h_thumb, h_fing, pick(ROBOT_THUMB), pick(ROBOT_FINGERS))
    return kin._grip


def finger_regions(kin, radius=0.015):
    """Per-finger contact regions: 5 human pads (thumb..little, MANO vertex ids) and 5 robot fingers (surface-point ids)."""
    if getattr(kin, "_fingers", None) is None:
        vt = kin.mano["right"].v_template
        d = torch.cdist(vt[TIPS_V], vt)
        hum = [(d[i] < radius).nonzero()[:, 0] for i in range(5)]
        idx, off = {}, 0
        for n, v in kin.rsurf.items():
            idx[n] = torch.arange(off, off + len(v), device=vt.device); off += len(v)
        rob = [torch.cat([idx[f"rh_{f}{p}"] for p in ("distal", "middle") if f"rh_{f}{p}" in idx])
               for f in ("th", "ff", "mf", "rf", "lf")]
        kin._fingers = (hum, rob)
    return kin._fingers


def grasp_loss(kin, sdf, P, P0, b, flags, mask, w_t, touch_mm=5.0, cap_mm=20.0):
    """Multi-finger grasp loss (training). While a hand holds the object (recorded flag), every finger that touches the
    object in the recorded grasp (gap <= touch_mm) must touch it in the prediction too; a finger that is off the object
    in the recording is only kept from being further off than there (floor = recorded gap). So the loss is zero for
    any grasp at least as closed as the recorded one -- it does not pull towards the recorded finger placement, only
    against a hand that holds with one point (flat palm, single fingertip). mm^2, per-gap capped at cap_mm.
    P / P0: predicted / ground-truth de-normalised param states [B,L,D]; flags: [B,L,2] holding flags."""
    hum, rob = finger_regions(kin)
    B, L = P.shape[:2]
    oid = b["obj_id"]

    def gaps(Q):
        V, _ = kin.human(Q, b["betas"], b["side"]); RS, _ = kin.robot(Q)
        hi = torch.cat(hum); ri = torch.cat(rob)
        sd = lambda pts: sdf(oid, kin.to_obj(Q, pts).reshape(B, -1, 3)).reshape(B, L, -1) * 1000  # noqa: E731
        dH, dR = sd(V[:, :, hi]), sd(RS[:, :, ri])
        split = lambda d, reg: torch.stack([s.min(-1).values for s in d.split([len(r) for r in reg], -1)], -1)  # noqa: E731
        return split(dH, hum), split(dR, rob)                                         # [B,L,5] each, mm

    gH, gR = gaps(P)
    with torch.no_grad():
        g0H, g0R = gaps(P0)
    term = lambda g, g0: (F.relu(g - g0.clamp(min=touch_mm)).clamp(max=cap_mm) ** 2).mean(-1)  # noqa: E731
    m = mask * w_t[:, None]
    wH, wR = flags[..., 0] * m, flags[..., 1] * m
    loss = (term(gH, g0H) * wH + term(gR, g0R) * wR).sum() / (wH.sum() + wR.sum()).clamp(min=1)
    with torch.no_grad():  # monitor: fingers touching while holding (prediction / recorded)
        nH = ((gH < touch_mm).float().sum(-1) * flags[..., 0] * mask).sum() / (flags[..., 0] * mask).sum().clamp(min=1)
        n0 = ((g0H < touch_mm).float().sum(-1) * flags[..., 0] * mask).sum() / (flags[..., 0] * mask).sum().clamp(min=1)
        nR = ((gR < touch_mm).float().sum(-1) * flags[..., 1] * mask).sum() / (flags[..., 1] * mask).sum().clamp(min=1)
        r0 = ((g0R < touch_mm).float().sum(-1) * flags[..., 1] * mask).sum() / (flags[..., 1] * mask).sum().clamp(min=1)
    return {"grasp": loss, "m_fingers_h": nH, "m_fingers_h_gt": n0, "m_fingers_r": nR, "m_fingers_r_gt": r0}


def obj_detached(P, lay):
    """P with the object pose cut from the graph: contact terms then move the hands, never the object"""
    Pd = P.clone()
    for k in ("o_pos", "o_rot"):
        Pd[..., lay.s(k)] = P[..., lay.s(k)].detach()
    return Pd


def rest_cost(kin, P, free, mask, rot_mm=50.0):
    """object at rest where no hand touches it (free [B,L] in frames t-1 and t): squared object displacement (mm) +
    rotation change (rot6d difference x rot_mm, a lever arm in mm)"""
    lay = kin.lay
    o, r = P[..., lay.s("o_pos")], P[..., lay.s("o_rot")]
    c = torch.zeros(P.shape[:2], device=P.device)
    step = ((o[:, 1:] - o[:, :-1]).norm(dim=-1) * 1000) ** 2 + ((r[:, 1:] - r[:, :-1]).norm(dim=-1) * rot_mm) ** 2
    c[:, 1:] = step * free[:, 1:] * free[:, :-1] * mask[:, 1:] * mask[:, :-1]
    return c


def phase_cost(kin, sdf, P, b, mask, flags=None, touch_mm=5.0, slip_mm=1.0, move_mm=2.0, full=False, hand_only=False,
               w_rest=0.0):
    """Phase-aware interaction cost on a de-normalised param state P [B,L,D].
    The handover phase of every frame comes from contact flags (default: the model's OWN predicted flags in P):
    who holds the object (giver alone, both, receiver alone, nobody) decides which constraints apply.
      pen      every hand, every frame: no point inside the object                        (all phases)
      grip     a holding hand touches: human with thumb AND an opposing finger (force-closure proxy),
               robot with any part (the Shadow hand often holds without its thumb)          (holder only)
      (slip of the contact points is only monitored: recorded fingertips slide ~3 mm/frame, so it is not a constraint)
      support  a moving object is touched by at least one hand (no floating)                 (nobody / transitions)
      clear    human and robot keep 5 mm apart where they are close                          (both-holding window)
      hand_only  contact terms (pen, grip, support, clear) see the object pose detached: the hands move to the
                 object, the object is never pulled towards a hand ("magnet")
      rest       (w_rest > 0) the object does not move in frames where no hand is within touch_mm
    Returns (per-sample cost [B] in mm^2, dict of per-term means)."""
    lay = kin.lay
    B, L = P.shape[:2]
    oid = b["obj_id"]
    c = (P[..., lay.s("contact")] > 0.5).float().detach() if flags is None else flags
    ch, cr = c[..., 0] * mask, c[..., 1] * mask
    V, J = kin.human(P, b["betas"], b["side"]); RS, RK = kin.robot(P)
    h_th, h_fi, r_th, r_fi = grip_regions(kin)

    Pc = obj_detached(P, lay) if hand_only else P
    sd = lambda pts: sdf(oid, kin.to_obj(Pc, pts).reshape(B, -1, 3)).reshape(B, L, -1) * 1000  # noqa: E731  mm
    hs = torch.arange(V.shape[2], device=P.device) if full else kin.hsub   # full: all 778 MANO vertices
    n0, n1 = len(hs), len(hs) + len(h_th)
    dH = sd(V[:, :, torch.cat([hs, h_th, h_fi])]); dR = sd(RS)
    nm = mask.sum(1).clamp(min=1)
    topk = lambda x: x.topk(min(16, x.shape[-1]), -1).values.mean(-1)  # noqa: E731
    pen = (topk(F.relu(-dH) ** 2) + topk(F.relu(-dR) ** 2)) * mask
    # grip: thumb + opposing finger within touch_mm while holding
    gap = lambda d: F.relu(d.min(-1).values - touch_mm) ** 2  # noqa: E731
    # (human: recorded grasps always oppose thumb + finger; the Shadow hand often holds without its thumb, so the
    #  robot only has to touch with any part -- calibrated on recorded clips, see check_guide.py)
    grip = (gap(dH[..., n0:n1]) + gap(dH[..., n1:])) * ch + gap(dR) * cr
    # slip: fingertip / distal keypoints near the surface keep their object-frame position while held in t and t+1
    tipH, tipR = kin.to_obj(P, J[:, :, 16:21]), kin.to_obj(P, RK[:, :, 1:])
    near = lambda d: (d.abs() < 15).float().detach()  # noqa: E731
    dJt = sd(J[:, :, 16:21]); dKt = sd(RK[:, :, 1:])
    vH = ((tipH[:, 1:] - tipH[:, :-1]).norm(dim=-1) * 1000 - slip_mm).clamp(min=0) ** 2
    vR = ((tipR[:, 1:] - tipR[:, :-1]).norm(dim=-1) * 1000 - slip_mm).clamp(min=0) ** 2
    slip = torch.zeros_like(pen)
    slip[:, 1:] = (vH * near(dJt[:, 1:]) * near(dJt[:, :-1])).mean(-1) * ch[:, 1:] * ch[:, :-1] + \
                  (vR * near(dKt[:, 1:]) * near(dKt[:, :-1])).mean(-1) * cr[:, 1:] * cr[:, :-1]
    # support: the object may only move while some hand touches it
    o = P[..., lay.s("o_pos")]
    spd = torch.zeros_like(pen); spd[:, 1:] = (o[:, 1:] - o[:, :-1]).norm(dim=-1).detach() * 1000
    moving = (spd > move_mm).float() * mask
    # capped at 25 mm: recorded clips have rare tracking outliers far from any hand; beyond the cap there is no push
    support = (F.relu(torch.minimum(dH.min(-1).values, dR.min(-1).values) - touch_mm).clamp(max=20.0)) ** 2 * moving
    # clearance between the two hands where they are close
    close = ((J[:, :, 0] - RK[:, :, 0]).norm(dim=-1).detach() < 0.15) & (mask > 0)
    clear = torch.zeros_like(pen)
    if close.any():
        hv = V[:, :, kin.hsub]
        dmin = torch.cdist(hv[close][:, ::2], RS[close][:, ::2]).min(-1).values * 1000
        clear = clear.index_put(close.nonzero(as_tuple=True), F.relu(5.0 - dmin).pow(2).mean(-1))
    terms = {"pen": pen, "grip": grip, "support": support, "clear": clear}
    if w_rest > 0:
        free = ((dH.min(-1).values > touch_mm) & (dR.min(-1).values > touch_mm)).float().detach()
        terms["rest"] = w_rest * rest_cost(kin, P, free, mask)
    per = {k: (v * mask).sum(1) / nm for k, v in terms.items()}
    cost = sum(per.values())
    per["slip_monitor"] = (slip * mask).sum(1) / nm   # NOT optimised: recorded fingertips slide ~3 mm/frame on the object
    return cost, {k: float(v.mean()) for k, v in per.items()}


def make_guide(kin, sdf, b, mean, std, mask, start=0.6, iters=3, lr=0.5, w_phys=None, max_step=0.05, log=None,
               hand_only=False, w_rest=0.0):
    """Phase-aware interaction guidance: called on the denoised estimate x0 (normalised) at EVERY step whose noise
    level s = t / T (DDPM) or tau (flow matching) is below `start`: `iters`
    minimum-norm steps that remove a fraction a(s) of the violation, a ramping from 0 at s = start to lr at s = 0
    (weak early, strong late).
    Unlike the end-of-sampling projection, contacts are shaped while the motion is still forming."""
    def guide(x0, s):
        if s >= start:
            return x0
        a = lr * (1 - s / start)                      # step fraction: 0 at s = start -> lr at s = 0
        z = x0.clone()
        for _ in range(iters):
            z.requires_grad_(True)
            cost, info = phase_cost(kin, sdf, z * std + mean, b, mask, full=True, hand_only=hand_only, w_rest=w_rest)
            g = torch.autograd.grad(cost.sum(), z)[0]     # samples are independent -> per-sample gradients
            with torch.no_grad():
                # minimum-norm (Gauss-Newton / Polyak) step towards cost = 0: only coordinates that reduce the
                # violation move, in proportion to it (an Adam step would also jitter every unrelated joint)
                k = a * cost / (g.pow(2).flatten(1).sum(1) + 1e-8)
                z = (z - (k[:, None, None] * g).clamp(-max_step, max_step)).detach()
        if log is not None:
            log.append({"s": float(s), **info})
        return z.detach()
    return guide
