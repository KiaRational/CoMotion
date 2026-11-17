"""
Neural network denoiser for the HandX style diffusion model.
"""

import math
import torch
import torch.nn as nn

from layout import agent_columns, DEFAULT_LAYOUT

def sinusoid(n, dim):
    """
    Sinusoidal positional encoding, as used in the original transformer paper.
    """
    pos = torch.arange(n)[:, None].float()
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe

def timestep_features(t, dim):
    """
    Turn noise level t into vector [B, dim]. MLP later turns it into timestep token
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None]
    return torch.cat([angles.cos(), angles.sin()], -1)  

def mlp(n_in, n_hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.GELU(), nn.Linear(n_hidden, n_out))


class PointEncoder(nn.Module):
    """
    Encode the 303D object point cloud into a set of P features, each summarizing a local region of the object.
    """
    def __init__(self, dim, P=64, k=32):
        super().__init__()
        self.P, self.k = P, k
        self.point = mlp(6, 128, dim)
        self.out = mlp(dim + 3, dim, dim)

    def forward(self, pc):
        xyz = pc[..., :3] * 10.0                                    
        f = self.point(torch.cat([xyz, pc[..., 3:]], -1))           # [B, N, dim] one feature per point
        anchors = xyz[:, :self.P]                                   # [B, P, 3]
        nearest = torch.cdist(anchors, xyz).topk(self.k, largest=False).indices      # [B, P, k] indices of k neighbours
        B, N, C = f.shape
        rows = (nearest + torch.arange(B, device=f.device)[:, None, None] * N).reshape(-1)
        neigh = f.reshape(B * N, C)[rows].view(B, self.P, self.k, C)                  # [B, P, k, dim] their features
        return self.out(torch.cat([neigh.max(2).values, anchors], -1))                # [B, P, dim]


class Conditions(nn.Module):
    """
    object tokens [B, 1+P, dim]:   1 global token from the BPS code + P local tokens from the point cloud
    role tokens   [B, 2, dim]:     direction token, hand-side token
    betas vector  [B, dim]:       the person's MANO hand shape

    This is for CFG (classifier free guidance) that needs a version of the model without conidtions
    """
    def __init__(self, dim, n_bps=1024, n_betas=10, P=64):
        super().__init__()
        self.bps = mlp(n_bps + 1, dim, dim)            # BPS code (1024 distances) + object radius -> 1 global token
        self.points = PointEncoder(dim, P)
        self.direction = nn.Embedding(2, dim)          # for "H->R" and one for "R->H"
        self.side = nn.Embedding(2, dim)               # "right hand" and one for "left hand"
        self.betas = mlp(n_betas, dim, dim)
        self.kind = nn.Embedding(4, dim)               # tells token types apart: 0 BPS, 1 point, 2 direction, 3 side
        self.null_obj = nn.Parameter(torch.zeros(1, 1 + P, dim))   # used when conditions are dropped
        self.null_role = nn.Parameter(torch.zeros(1, 2, dim))

    def forward(self, cond, drop):
        glob = self.bps(torch.cat([cond["obj_bps"] * 10.0, cond["obj_radius"][:, None] * 10.0], -1))  # [B, dim]
        obj = torch.cat([(glob + self.kind.weight[0])[:, None],
                         self.points(cond["obj_points"]) + self.kind.weight[1]], 1)                  # [B, 1+P, dim]
        role = torch.stack([self.direction(cond["direction"]) + self.kind.weight[2],
                            self.side(cond["side"]) + self.kind.weight[3]], 1)                       # [B, 2, dim]
        d = drop[:, None, None]                         # broadcast "drop this clip?" over tokens and channels
        obj = torch.where(d, self.null_obj.expand_as(obj), obj)
        role = torch.where(d, self.null_role.expand_as(role), role)
        return obj, role, self.betas(cond["betas"])


# Transformer block
class Block(nn.Module):
    def __init__(self, dim, heads, ff, dropout, n_groups=3):
        super().__init__()
        self.ln_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln_cross = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_groups)])
        self.cross_attn = nn.ModuleList([nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
                                         for _ in range(n_groups)])
        self.ln_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, dim))
        self.drop = nn.Dropout(dropout)   # randomly zeroes a few numbers during training to combat overfitting

    def forward(self, z, groups, pad):
        """z [B, S, dim]: the sequence [t, frames] 
        groups: [object tokens, role tokens, start tokens]
        pad [B, S]: True where a frame is padding -> nobody attends to it.
        """
        q = self.ln_self(z)
        z = z + self.drop(self.self_attn(q, q, q, key_padding_mask=pad, need_weights=False)[0])
        z = z + sum(self.drop(attn(ln(z), c, c, need_weights=False)[0])                 # HandX: one cross-attention
                    for ln, attn, c in zip(self.ln_cross, self.cross_attn, groups))      # sumed per group (object, role, start)
        return z + self.drop(self.ff(self.ln_ff(z)))

class Denoiser(nn.Module):
    """Predicts the clean clip from a noisy one.

    forward(x, t, cond, start, mask, drop) -> x0_hat [B, L, D]
        x      [B, L, D]:  the noisy clip (normalised)
        t      [B]:        noise level of each clip (integer 0..T-1)
        cond   dict:       direction [B] (0 H->R, 1 R->H), side [B] (0 right, 1 left), betas [B, 10],
                            obj_points [B, N, 6], obj_bps [B, 1024], obj_radius [B]
        start  [B, D]:     the clean first frame (start pose of all three agents), normalised
        mask   [B, L]:     1 = real frame, 0 = padding
        drop   bool:       replace the conditions (and start pose) by null tokens, for classifier-free guidance
    """

    def __init__(self, D=303, layout=DEFAULT_LAYOUT, independent=False, dim=384, layers=8, heads=6, ff=1536,
                 dropout=0.1, max_len=512, P=64):
        super().__init__()
        self.D, self.dim, self.independent = D, dim, independent

        # Joint mode there is ONE "agent" that owns all 303 columns. In independent mode there are three (robot, human, object).
        self.agents = agent_columns(layout) if independent else [list(range(D))]
        for a, cols in enumerate(self.agents):
            self.register_buffer(f"cols{a}", torch.tensor(cols), persistent=False)   # moves to the GPU with the model
        n = len(self.agents)
        self.enc = nn.ModuleList([mlp(len(c), dim, dim) for c in self.agents])        # F: frame -> token (per agent)
        self.dec = nn.ModuleList([mlp(dim, dim, len(c)) for c in self.agents])        # G: token -> frame (per agent)
        self.start_proj = nn.ModuleList([nn.Linear(len(c), dim) for c in self.agents])  # start pose -> token
        self.agent_emb = nn.Embedding(n, dim)                                         # identify agent (human, robot, object) to the transformer
        self.t_mlp = mlp(dim, dim, dim)                                               # timestep -> timestep token
        self.cond = Conditions(dim, P=P)
        self.null_start = nn.Parameter(torch.zeros(1, 2, dim))
        self.register_buffer("pos", sinusoid(max_len + 1, dim), persistent=False)    # positional encoding table
        self.blocks = nn.ModuleList([Block(dim, heads, ff, dropout) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(dim)

    def forward(self, x, t, cond, start, mask=None, drop=False):
        B, L, _ = x.shape
        if isinstance(drop, bool):
            drop = torch.full((B,), drop, device=x.device)
        obj, role, betas = self.cond(cond, drop)                                      # shared condition tokens
        t_tok = self.t_mlp(timestep_features(t, self.dim))                            # [B, dim]
        m = torch.ones(B, L, device=x.device) if mask is None else mask
        pad = torch.cat([torch.zeros(B, 1, device=x.device), 1 - m], 1) > 0.5        # the t token is never padding

        # Build one token sequence per agent
        # For independent mode, stack the sequences so that the same Transformer processes each agent separately and they cannot see each other

        seqs, start_groups = [], []
        for a in range(len(self.agents)):
            cols = getattr(self, f"cols{a}")
            frames = self.enc[a](x[:, :, cols])                                       # [B, L, dim]
            seq = torch.cat([t_tok[:, None], frames], 1)                              # [B, 1+L, dim]  = [t; frames]
            seqs.append(seq + self.pos[:L + 1] + self.agent_emb.weight[a])            # + position + agent identity
            st = torch.stack([self.start_proj[a](start[:, cols]), betas], 1)          # [B, 2, dim] START group
            start_groups.append(torch.where(drop[:, None, None], self.null_start.expand_as(st), st))
        n = len(seqs)
        z = torch.cat(seqs, 0)                                                        # [n*B, 1+L, dim]
        groups = [obj.repeat(n, 1, 1), role.repeat(n, 1, 1), torch.cat(start_groups, 0)]
        pad = pad.repeat(n, 1)

        for block in self.blocks:
            z = block(z, groups, pad)

        z = self.ln_out(z[:, 1:]).view(n, B, L, -1)                                  # drop the t token, split agents
        out = torch.zeros_like(x)
        for a in range(n):
            out[:, :, getattr(self, f"cols{a}")] = self.dec[a](z[a])                  # each agent fills its columns
        return out
