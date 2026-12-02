"""Feature layout helpers (see preprocess/07_build_dataset/preprocess.py), losses and decoding to world tracks."""
import json
from pathlib import Path
import numpy as np
import torch


class Layout:
    def __init__(self, data_dir):
        m = json.load(open(Path(data_dir) / "meta.json"))
        self.D, self.L = m["D"], {k: tuple(v) for k, v in m["layout"].items()}
        idx = lambda *ks: sorted(i for k in ks for i in range(*self.L[k]))  # noqa: E731
        # streams for imputation: what belongs to the human, the robot, the object
        self.human = idx("h_root", "h_rot", "h_pose", "h_joints", "h_sd") + [self.L["contact"][0]]
        self.robot = idx("r_pos", "r_rot", "r_joints", "r_kp", "r_sd") + [self.L["contact"][0] + 1]
        self.object = idx("o_pos", "o_rot")

    def s(self, k):
        return slice(*self.L[k])

    def stream_mask(self, streams, shape, device):
        m = torch.zeros(shape[-1], device=device)
        for s in streams:
            m[getattr(self, s)] = 1.0
        return m.expand(shape)


def rot6d_to_matrix(d):
    """[...,6] (first two columns, as written by preprocess.rot6d) -> [...,3,3]"""
    a, b = d[..., :3], d[..., 3:]
    x = torch.nn.functional.normalize(a, dim=-1)
    y = torch.nn.functional.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


def rigidity_loss(x, contact, mask, lay):
    """Contact-rigidity (handover-specific): while a hand holds the object in two consecutive frames, the object
    position expressed in that hand's frame must not change. x: de-normalised features [B,L,D] (metres);
    contact: ground-truth contact flags [B,L,2]; returns mean displacement (cm) over held frame pairs."""
    o = x[..., lay.s("o_pos")]
    out = []
    for k, (p, r) in enumerate((("h_root", "h_rot"), ("r_pos", "r_rot"))):
        R = rot6d_to_matrix(x[..., lay.s(r)])
        rel = torch.einsum("blji,blj->bli", R, o - x[..., lay.s(p)])  # object in hand frame
        held = contact[:, 1:, k] * contact[:, :-1, k] * mask[:, 1:] * mask[:, :-1]
        d = (rel[:, 1:] - rel[:, :-1]).norm(dim=-1) * 100
        out.append((d * held).sum() / held.sum().clamp(min=1))
    return out[0] + out[1]


def _rot_err_deg(Ra, Rb):
    """smooth rotation difference ~ angle in degrees (||Ra - Rb||_F = 2 sqrt(2) sin(theta/2))"""
    return ((Ra - Rb).pow(2).sum((-1, -2)) + 1e-8).sqrt() * (57.2958 / 1.41421)


def hold_losses(x, contact, mask, lay, w_t=None):
    """Rigid holding + resting object (handover-specific), absolute constraints (no reference to the recording, so they
    hold for NEW motions too). x: de-normalised features [B,L,D] (metres); contact [B,L,2] holding flags (0..1);
    w_t [B] optional per-sample weight (low noise -> 1).
      hold_rot / hold_pos  while a hand holds the object in t and t+1, the object's pose in THAT HAND'S frame does not
                           change (deg, cm): it moves with the hand, no spinning or sliding on its own
      rest                 while no hand holds it, the object does not move (cm + deg/10)"""
    Ro, o = rot6d_to_matrix(x[..., lay.s("o_rot")]), x[..., lay.s("o_pos")]
    pair = mask[:, 1:] * mask[:, :-1]
    if w_t is not None:
        pair = pair * w_t[:, None]
    eye = torch.eye(3, device=x.device)
    step = lambda R: _rot_err_deg(torch.einsum("blji,bljk->blik", R[:, :-1], R[:, 1:]), eye)  # noqa: E731  deg t -> t+1
    rot, pos, n = 0.0, 0.0, 0.0
    for k, (p, r) in enumerate((("h_root", "h_rot"), ("r_pos", "r_rot"))):
        Rh = rot6d_to_matrix(x[..., lay.s(r)])
        Rr = Rh.transpose(-1, -2) @ Ro                                           # object orientation in the hand frame
        pr = torch.einsum("blji,blj->bli", Rh, o - x[..., lay.s(p)])             # object position in the hand frame
        held = contact[:, 1:, k] * contact[:, :-1, k] * pair
        rot = rot + (step(Rr) * held).sum()
        pos = pos + (((pr[:, 1:] - pr[:, :-1]).pow(2).sum(-1) + 1e-10).sqrt() * 100 * held).sum()
        n = n + held.sum()
    free = (1 - contact[:, 1:].amax(-1)) * (1 - contact[:, :-1].amax(-1)) * pair
    rest = ((((o[:, 1:] - o[:, :-1]).pow(2).sum(-1) + 1e-10).sqrt() * 100 + step(Ro) / 10) * free).sum()
    n = torch.as_tensor(n).clamp(min=1)
    return {"hold_rot": rot / n, "hold_pos": pos / n, "rest": rest / free.sum().clamp(min=1)}


def to_world_tracks(f, meta, mano_layer=None):
    """De-normalised features [L,D] (numpy) of one window + its sequence meta -> DexH2R-format tensors
    (left/right_mano [L,61], qpos [L,30], obj_pose [L,4,4]) in the world frame."""
    from scipy.spatial.transform import Rotation as Rot
    RC, o = np.array(meta["R_world_to_C"]), np.array(meta["origin"])
    toW = lambda P: P @ RC + o  # noqa: E731
    m6 = lambda d: rot6d_to_matrix(torch.as_tensor(d, dtype=torch.float64)).numpy()  # noqa: E731
    L = len(f)
    mano = np.zeros((L, 61))
    mano[:, :3] = toW(f[:, 0:3]) - np.array(meta["mano_J0"])
    mano[:, 3:6] = Rot.from_matrix(RC.T @ m6(f[:, 3:9])).as_rotvec()
    mano[:, 6:51] = Rot.from_matrix(m6(f[:, 9:99].reshape(L, 15, 6)).reshape(-1, 3, 3)).as_rotvec().reshape(L, 45)
    mano[:, 51:] = np.array(meta["betas"])
    q = np.zeros((L, 30))
    q[:, :3] = toW(f[:, 162:165]); q[:, 3:6] = Rot.from_matrix(RC.T @ m6(f[:, 165:171])).as_rotvec(); q[:, 8:30] = f[:, 171:193]
    op = np.tile(np.eye(4), (L, 1, 1)); op[:, :3, 3] = toW(f[:, 193:196]); op[:, :3, :3] = RC.T @ m6(f[:, 196:202])
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return {f"{meta['side']}_mano.pt": t(mano), "qpos.pt": t(q), "obj_pose.pt": t(op)}


def known_mask(lay, mode, shape, start=True):
    """[B,L,D] 0/1 mask of what is GIVEN. mode [B] long: 0 = nothing (joint), 1 = human + object, 2 = robot + object.
    start: frame 0 (start pose of all three agents) is always given."""
    B, L, D = shape
    dev = mode.device
    hm = lay.stream_mask(("human", "object"), (D,), dev)
    rm = lay.stream_mask(("robot", "object"), (D,), dev)
    per = torch.where((mode == 1)[:, None], hm, torch.where((mode == 2)[:, None], rm, torch.zeros_like(hm)))
    km = per[:, None, :].expand(B, L, D).clone()
    if start:
        km[:, 0] = 1.0
    return km


def indep_masks(lay, stream, shape, device, start=True):
    """Independent-motion baseline (one model per agent). Returns (km, hide), both [B,L,D] 0/1:
    km   = everything except `stream` is 'given' (loss / sampling only touch the own stream; frame 0 given if start)
    hide = the other agents after frame 0, which the network must NOT see (zeroed in its input = data mean)."""
    own = lay.stream_mask((stream,), shape, device)
    km = (1 - own).clone()
    hide = km.clone()
    if start:
        km[:, 0] = 1.0
    hide[:, 0] = 0.0
    return km, hide


MODES = {"joint": 0, "robot": 1, "human": 2}  # sample.py mode name -> known_mask mode (robot = generate the robot)


def distance_map_loss(x, x0, mask, lay, near=0.3):
    """Interaction (InterGen-style DM) loss: distances between the 21 human joints and the 6 robot keypoints must match
    the data, for pairs that are within `near` metres in the data. x, x0 de-normalised [B,L,D]; returns cm."""
    hj = lambda f: f[..., lay.s("h_joints")].unflatten(-1, (21, 3))  # noqa: E731
    rk = lambda f: f[..., lay.s("r_kp")].unflatten(-1, (6, 3))  # noqa: E731
    d = torch.cdist(hj(x).flatten(0, 1), rk(x).flatten(0, 1))
    d0 = torch.cdist(hj(x0).flatten(0, 1), rk(x0).flatten(0, 1))
    w = (d0 < near).float() * mask.flatten()[:, None, None]
    return ((d - d0).abs() * w).sum() * 100 / w.sum().clamp(min=1)


def net_kwargs(a, lay):
    """constructor kwargs from train args (dict or Namespace)"""
    g = (lambda k, d=None: a.get(k, d)) if isinstance(a, dict) else (lambda k, d=None: getattr(a, k, d))
    if g("arch") == "unet":
        return dict(base=g("base"), mults=tuple(int(m) for m in str(g("mults")).split(",")))
    if g("arch") == "transformer":
        return dict(dim=g("dim"), layers=g("layers"))
    kw = dict(groups=[lay.human, lay.robot, lay.object], dim=g("dim"), layers=g("layers"), n_pts=g("n_pts", 64))
    if g("arch") == "cond":
        kw["dropout"] = g("dropout", 0.1)
    return kw
