"""Denoisers: 1D UNet with adaptive group normalisation (DiffH2O / GMD) and an MDM-style transformer.

Both map (x_t [B,L,D], t, cond) -> x0 [B,L,D]. The condition embedding is the sum of
  timestep (sinusoidal -> MLP) + direction (H->R / R->H) + hand side + MANO betas (MLP) + object (BPS -> MLP, + radius)
Classifier-free guidance: with drop=True (or per-sample during training) the non-timestep conditions are replaced by
learned null embeddings.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.cos(), a.sin()], -1)


class CondEncoder(nn.Module):
    def __init__(self, dim, n_bps=1024, n_betas=10):
        super().__init__()
        self.dim = dim
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.direction = nn.Embedding(2, dim)
        self.side = nn.Embedding(2, dim)
        self.betas = nn.Sequential(nn.Linear(n_betas, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.obj = nn.Sequential(nn.Linear(n_bps + 1, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.null = nn.Parameter(torch.zeros(dim))

    def forward(self, t, cond, drop):
        """drop: bool or [B] bool tensor -> use the null condition for those samples."""
        e_t = self.t_mlp(timestep_embedding(t, self.dim))
        c = (self.direction(cond["direction"]) + self.side(cond["side"]) + self.betas(cond["betas"])
             + self.obj(torch.cat([cond["obj_bps"] * 10.0, cond["obj_radius"][:, None] * 10.0], -1)))  # dm-scale inputs
        if isinstance(drop, bool):
            drop = torch.full((len(t),), drop, device=t.device)
        c = torch.where(drop[:, None], self.null.expand_as(c), c)
        return e_t, c


# ---------------------------------------------------------------- UNet (AdaGN)
class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, k=5, dropout=0.1, groups=32):
        super().__init__()
        self.n1 = nn.GroupNorm(min(groups, cin), cin); self.c1 = nn.Conv1d(cin, cout, k, padding=k // 2)
        self.emb = nn.Linear(emb, 2 * cout)
        self.n2 = nn.GroupNorm(min(groups, cout), cout); self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.emb(F.silu(e))[..., None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b  # adaptive group normalisation
        return self.skip(x) + self.c2(self.drop(F.silu(h)))


class UNet1D(nn.Module):
    def __init__(self, D, base=256, mults=(1, 2, 2), n_res=2, dropout=0.1):
        super().__init__()
        emb = base * 4
        self.cond = CondEncoder(emb)
        self.inp = nn.Conv1d(D, base, 3, padding=1)
        chans, self.down, self.up = [base], nn.ModuleList(), nn.ModuleList()
        c = base
        for i, m in enumerate(mults):
            for _ in range(n_res):
                self.down.append(ResBlock(c, base * m, emb, dropout=dropout)); c = base * m; chans.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.Conv1d(c, c, 3, stride=2, padding=1)); chans.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, emb, dropout=dropout), ResBlock(c, c, emb, dropout=dropout)])
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(n_res + 1):
                self.up.append(ResBlock(c + chans.pop(), base * m, emb, dropout=dropout)); c = base * m
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv1d(c, D, 3, padding=1))
        self.n_down = len(mults) - 1

    def forward(self, x, t, cond, drop=False, mask=None):
        e_t, c = self.cond(t, cond, drop)
        e = e_t + c
        L = x.shape[1]; pad = (-L) % (2 ** self.n_down)
        h = F.pad(x.transpose(1, 2), (0, pad))
        h = self.inp(h); hs = [h]
        for m in self.down:
            h = m(h, e) if isinstance(m, ResBlock) else m(h); hs.append(h)
        for m in self.mid:
            h = m(h, e)
        for m in self.up:
            h = m(torch.cat([h, hs.pop()], 1), e) if isinstance(m, ResBlock) else m(h)
        return self.out(h)[..., :L].transpose(1, 2)


# ---------------------------------------------------------------- Transformer (MDM-style)
class TransformerDenoiser(nn.Module):
    def __init__(self, D, dim=512, layers=8, heads=4, ff=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.cond = CondEncoder(dim)
        self.inp = nn.Linear(D, dim)
        pe = torch.zeros(max_len + 1, dim); pos = torch.arange(max_len + 1)[:, None]
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, ff, dropout, activation="gelu",
                                                                    batch_first=True, norm_first=True), layers)
        self.out = nn.Linear(dim, D)

    def forward(self, x, t, cond, drop=False, mask=None):
        e_t, c = self.cond(t, cond, drop)
        h = torch.cat([(e_t + c)[:, None], self.inp(x)], 1) + self.pe[: x.shape[1] + 1]
        kpm = None if mask is None else torch.cat([torch.zeros_like(mask[:, :1]), mask], 1) < 0.5
        return self.out(self.enc(h, src_key_padding_mask=kpm)[:, 1:])


# ---------------------------------------------------------------- Interaction-aware denoiser
class PointEncoder(nn.Module):
    """Object point cloud [B,N,6] (object-frame xyz + normal) -> P local tokens + 1 global vector.
    Shared per-point MLP, then the points are grouped onto P fixed anchor points (first P of the cloud, the clouds are
    already randomly sampled) by nearest anchor and max-pooled: a light PointNet++-style set abstraction."""

    def __init__(self, dim, P=64):
        super().__init__()
        self.P = P
        self.mlp1 = nn.Sequential(nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, 256))
        self.mlp2 = nn.Sequential(nn.Linear(256 + 3, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, pc):
        xyz = pc[..., :3] * 10.0  # dm, so a ~10 cm object spans ~1
        f = self.mlp1(torch.cat([xyz, pc[..., 3:]], -1))                     # [B,N,256]
        anc = xyz[:, : self.P]                                               # [B,P,3]
        a = torch.cdist(xyz, anc).argmin(-1)                                 # [B,N] nearest anchor
        g = torch.full((f.shape[0], self.P, f.shape[2]), -1e4, device=f.device, dtype=f.dtype)
        g = g.scatter_reduce(1, a[..., None].expand_as(f), f, "amax", include_self=True)
        tok = self.mlp2(torch.cat([g, anc], -1))                             # [B,P,dim]
        return tok, tok.max(1).values


class AdaLN(nn.Module):
    def __init__(self, dim, n):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mod = nn.Linear(dim, 3 * n * dim); nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)
        self.n = n

    def forward(self, e):
        """e [B,dim] -> n triples (shift, scale, gate), each [B,1,dim]"""
        m = self.mod(F.silu(e))[:, None].chunk(3 * self.n, -1)
        return [m[3 * i: 3 * i + 3] for i in range(self.n)]


class InteractionBlock(nn.Module):
    """Per agent: temporal self-attention over its own motion, then cross-attention to the OTHER agents' motion and the
    object-shape tokens, then an FFN. Weights are shared between agents (agent identity comes from an embedding)."""

    def __init__(self, dim, heads, ff, dropout):
        super().__init__()
        self.ada = AdaLN(dim, 3)
        self.sa = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ca = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln_kv = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, h, e, kpm, pts, pts_kpm):
        """h [B,A,S,dim] tokens of A agents; e [B,dim]; kpm [B,S] True = padding; pts [B,P,dim]; pts_kpm [B,P]."""
        B, A, S, C = h.shape
        (s1, c1, g1), (s2, c2, g2), (s3, c3, g3) = self.ada(e)
        mod = lambda x, s, c: self.norm(x) * (1 + c) + s  # noqa: E731
        # 1) own motion over time
        x = h.reshape(B * A, S, C)
        q = mod(x, s1.repeat_interleave(A, 0), c1.repeat_interleave(A, 0))
        x = x + g1.repeat_interleave(A, 0) * self.sa(q, q, q, key_padding_mask=kpm.repeat_interleave(A, 0),
                                                     need_weights=False)[0]
        h = x.view(B, A, S, C)
        # 2) the other agents (all frames) + object shape
        kv_all = self.ln_kv(h)
        outs = []
        for a in range(A):
            others = [kv_all[:, b] for b in range(A) if b != a]
            kv = torch.cat(others + [pts], 1)
            km = torch.cat([kpm] * (A - 1) + [pts_kpm], 1)
            q = mod(h[:, a], s2, c2)
            outs.append(h[:, a] + g2 * self.ca(q, kv, kv, key_padding_mask=km, need_weights=False)[0])
        h = torch.stack(outs, 1)
        # 3) FFN
        return h + g3[:, None] * self.ff(mod(h, s3[:, None], c3[:, None]))


class InteractionDenoiser(nn.Module):
    """Agents = human hand, robot hand, object; each is its own token sequence (one token per frame) plus a START token
    built from its pose in the first frame. Inputs per sample:
      x_t [B,L,D] (known parts, incl. frame 0, are clean), t, direction, side, betas, object BPS + radius,
      object point cloud + normals, cond["known_mask"] [B,L,D] (which agent streams are given).
    The (optional) clean known agents enter the same way as noisy ones, flagged by a 'known' embedding."""

    def __init__(self, D, groups, dim=512, layers=8, heads=8, ff=1024, dropout=0.1, max_len=512, n_pts=64):
        super().__init__()
        self.groups = [torch.as_tensor(g) for g in groups]
        for k, g in enumerate(self.groups):
            self.register_buffer(f"g{k}", g, persistent=False)
        A = len(groups)
        self.cond = CondEncoder(dim)
        self.pts = PointEncoder(dim, n_pts)
        self.null_pts = nn.Parameter(torch.zeros(1, 1, dim))
        self.inp = nn.ModuleList([nn.Linear(len(g), dim) for g in groups])
        self.start = nn.ModuleList([nn.Linear(len(g), dim) for g in groups])
        self.null_start = nn.Parameter(torch.zeros(A, dim))
        self.out = nn.ModuleList([nn.Linear(dim, len(g)) for g in groups])
        self.agent = nn.Embedding(A, dim)
        self.known = nn.Embedding(2, dim)
        self.kind = nn.Embedding(2, dim)  # 0 = start token, 1 = frame token
        pe = torch.zeros(max_len + 1, dim); pos = torch.arange(max_len + 1)[:, None]
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.blocks = nn.ModuleList([InteractionBlock(dim, heads, ff, dropout) for _ in range(layers)])
        self.final = AdaLN(dim, 1)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x, t, cond, drop=False, mask=None):
        B, L, D = x.shape
        e_t, c = self.cond(t, cond, drop)
        if isinstance(drop, bool):
            drop = torch.full((B,), drop, device=x.device)
        ptok, pglob = self.pts(cond["obj_points"])
        e = e_t + torch.where(drop[:, None], torch.zeros_like(pglob), c + pglob)
        km = cond.get("known_mask")
        toks = []
        for a, g in enumerate(self.groups):
            g = getattr(self, f"g{a}")
            st = self.start[a](x[:, 0, g])                                     # start pose of this agent (frame 0)
            st = torch.where(drop[:, None], self.null_start[a].expand_as(st), st)
            known = (km[:, 1:, g].amax((1, 2)) > 0.5).long() if km is not None else torch.zeros(B, dtype=torch.long, device=x.device)
            seq = torch.cat([st[:, None] + self.kind.weight[0], self.inp[a](x[:, :, g]) + self.kind.weight[1]], 1)
            toks.append(seq + self.pe[: L + 1] + self.agent.weight[a] + self.known(known)[:, None])
        h = torch.stack(toks, 1)                                               # [B,A,L+1,dim]
        m = torch.ones(B, L, device=x.device) if mask is None else mask
        kpm = torch.cat([torch.ones_like(m[:, :1]), m], 1) < 0.5
        pts = torch.cat([self.null_pts.expand(B, 1, -1), ptok], 1)
        pkpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), drop[:, None].expand(B, ptok.shape[1])], 1)
        for blk in self.blocks:
            h = blk(h, e, kpm, pts, pkpm)
        (s, sc, _), = self.final(e)
        h = self.norm(h) * (1 + sc[:, None]) + s[:, None]
        out = torch.zeros_like(x)
        for a in range(len(self.groups)):
            out[:, :, getattr(self, f"g{a}")] = self.out[a](h[:, a, 1:])
        return out




# ---------------------------------------------------------------- Grouped-condition transformer (HandX-style)
class CondBlock(nn.Module):
    """pre-norm: self-attention over frames -> per-group cross-attention, fused residually (HandX: z + sum_k CA(z, C_k))
    -> feed-forward"""

    def __init__(self, dim, heads, ff, dropout, n_groups):
        super().__init__()
        self.n1 = nn.LayerNorm(dim); self.sa = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.nq = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_groups)])
        self.nk = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_groups)])
        self.ca = nn.ModuleList([nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True) for _ in range(n_groups)])
        self.n3 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, kpm, groups):
        q = self.n1(h)
        h = h + self.drop(self.sa(q, q, q, key_padding_mask=kpm, need_weights=False)[0])
        h = h + sum(self.drop(ca(nq(h), nk(c), nk(c), need_weights=False)[0])
                    for ca, nq, nk, c in zip(self.ca, self.nq, self.nk, groups))
        return h + self.drop(self.ff(self.n3(h)))


class CondTransformer(nn.Module):
    """HandX-style denoiser for CoMotion. Motion: one token per frame (all agents, MLP encoder of x_t AND the given-parts
    mask), timestep token prepended. Conditions are NOT summed into one vector; they form separate token groups, each
    with its own cross-attention:
      human       : MANO betas, hand side, human start pose (frame 0)
      robot       : robot start pose
      object      : global shape (BPS + radius), 64 local point-cloud tokens, object start pose
      interaction : handover direction
    CFG: drop=True replaces every group by its learned null tokens."""

    def __init__(self, D, groups, dim=512, layers=12, heads=8, ff=1024, dropout=0.1, max_len=512, n_pts=64,
                 n_bps=1024, n_betas=10):
        super().__init__()
        self.idx = [torch.as_tensor(g) for g in groups]
        for k, g in enumerate(self.idx):
            self.register_buffer(f"g{k}", g, persistent=False)
        self.inp = nn.Sequential(nn.Linear(2 * D, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.dim = dim
        mlp = lambda i: nn.Sequential(nn.Linear(i, dim), nn.SiLU(), nn.Linear(dim, dim))  # noqa: E731
        self.betas, self.side = mlp(n_betas), nn.Embedding(2, dim)
        self.start = nn.ModuleList([mlp(len(g)) for g in groups])                   # human, robot, object start pose
        self.shape = mlp(n_bps + 1); self.pts = PointEncoder(dim, n_pts)
        self.direction = nn.Embedding(2, dim)
        self.n_tok = [3, 1, 2 + n_pts, 1]                                           # tokens per group
        self.tok_type = nn.ParameterList([nn.Parameter(torch.randn(n, dim) * 0.02) for n in self.n_tok])
        self.null = nn.ParameterList([nn.Parameter(torch.zeros(n, dim)) for n in self.n_tok])
        pe = torch.zeros(max_len + 1, dim); pos = torch.arange(max_len + 1)[:, None]
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.blocks = nn.ModuleList([CondBlock(dim, heads, ff, dropout, len(self.n_tok)) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, D))

    def cond_groups(self, x, cond, drop):
        B = len(x)
        s0 = [self.start[k](x[:, 0, getattr(self, f"g{k}")]) for k in range(len(self.idx))]   # frame 0 is always given
        ptok, _ = self.pts(cond["obj_points"])
        shape = self.shape(torch.cat([cond["obj_bps"] * 10.0, cond["obj_radius"][:, None] * 10.0], -1))
        g = [torch.stack([self.betas(cond["betas"]), self.side(cond["side"]), s0[0]], 1),
             s0[1][:, None],
             torch.cat([shape[:, None], s0[2][:, None], ptok], 1),
             self.direction(cond["direction"])[:, None]]
        if isinstance(drop, bool):
            drop = torch.full((B,), drop, device=x.device)
        return [torch.where(drop[:, None, None], nl.expand_as(gi), gi + ty) for gi, ty, nl in zip(g, self.tok_type, self.null)]

    def forward(self, x, t, cond, drop=False, mask=None):
        B, L, D = x.shape
        km = cond.get("known_mask")
        km = torch.zeros_like(x) if km is None else km.expand_as(x)
        tok = self.t_mlp(timestep_embedding(t, self.dim))[:, None]
        h = torch.cat([tok, self.inp(torch.cat([x, km], -1))], 1) + self.pe[: L + 1]
        m = torch.ones(B, L, device=x.device) if mask is None else mask
        kpm = torch.cat([torch.ones_like(m[:, :1]), m], 1) < 0.5
        groups = self.cond_groups(x, cond, drop)
        for blk in self.blocks:
            h = blk(h, kpm, groups)
        return self.out(self.norm(h[:, 1:]))


def build(name, D, **kw):
    return {"unet": UNet1D, "transformer": TransformerDenoiser, "interact": InteractionDenoiser,
            "cond": CondTransformer}[name](D, **kw)
