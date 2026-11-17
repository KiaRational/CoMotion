"""
Conditional VAE model network
"""

import torch
import torch.nn as nn
from model import Conditions, Block, mlp, sinusoid


class CVAE(nn.Module):
    """
    forward(x, cond, start, mask)  -> x_hat [B, L, D], mu [B, Z], logvar [B, Z]     
    sample(cond, start, L, mask)   -> x_hat [B, L, D] 

    x       :   [B, L, D] normalized real window
    cond    :   direction, side, betas, obj_points, obj_bps, obj_radius
    start   :   [B, D] first frame, normalized
    mask    :   [B, L] 1 = real frame, 0 = padding
    """

    def __init__(self, D=303, dim=384, enc_layers=4, dec_layers=8, heads=6, ff=1536, dropout=0.1, latent=64,
                 max_len=512, P=64):
        super().__init__()
        self.D, self.dim, self.latent = D, dim, latent
        self.cond = Conditions(dim, P=P)                                  # shared by encoder and decoder
        self.start_proj = nn.Linear(D, dim)                               
        self.register_buffer("pos", sinusoid(max_len + 2, dim), persistent=False)

        # encoder: q(z | x, c)
        self.enc_in = mlp(D, dim, dim)                                    
        self.dist_tok = nn.Parameter(torch.randn(1, 2, dim) * 0.02)       # MU and LOGVAR tokens
        self.enc_blocks = nn.ModuleList([Block(dim, heads, ff, dropout) for _ in range(enc_layers)])
        self.enc_ln = nn.LayerNorm(dim)
        self.to_mu, self.to_logvar = nn.Linear(dim, latent), nn.Linear(dim, latent)

        # decoder: p(x | z, c)
        self.z_proj = mlp(latent, dim, dim)                               # z to token
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)          # mark as a frame query, so taht the decoder can diffrentiate from the z token
        self.dec_blocks = nn.ModuleList([Block(dim, heads, ff, dropout) for _ in range(dec_layers)])
        self.dec_ln = nn.LayerNorm(dim)
        self.dec_out = mlp(dim, dim, D)                                   #  frame offset token from the start pose

    def groups(self, cond, start):
        """
        Cross-attention groups of model.py's Block, i.e, [object tokens, role tokens, start tokens].
        """
        B = start.shape[0]
        no_drop = torch.zeros(B, dtype=torch.bool, device=start.device)  # no cfg for VAE
        obj, role, betas = self.cond(cond, no_drop)
        st = torch.stack([self.start_proj(start), betas], 1)              # [B, 2, dim]
        return [obj, role, st]

    @staticmethod
    def _pad(mask, B, L, n_extra, dev):
        """
        Returns a boolean mask for the attention layers, where True indicates the padded positions.
        """
        if mask is None:
            m = torch.ones(B, L, device=dev)
        else:
            m  = mask
        return torch.cat([torch.zeros(B, n_extra, device=dev), 1 - m], 1) > 0.5     # True = pad, False = real

    def encode(self, x, groups, mask=None):
        """
        Returns mu and logvar of q(z | x, c)
        """
        B, L, _ = x.shape
        seq = torch.cat([self.dist_tok.expand(B, -1, -1), self.enc_in(x)], 1) + self.pos[:L + 2]
        pad = self._pad(mask, B, L, 2, x.device)
        for blk in self.enc_blocks:
            seq = blk(seq, groups, pad)
        s = self.enc_ln(seq[:, :2])
        mu = self.to_mu(s[:, 0]).float()
        logvar = self.to_logvar(s[:, 1]).float().clamp(-10.0, 10.0)      # to keep exp(logvar) finite
        return mu, logvar

    def decode(self, z, groups, start, L, mask=None):
        B = z.shape[0]
        zt = self.z_proj(z)[:, None]                                      # [B, 1, dim]
        seq = torch.cat([zt, (zt + self.query).expand(B, L, -1)], 1) + self.pos[:L + 1]
        pad = self._pad(mask, B, L, 1, z.device)
        for blk in self.dec_blocks:
            seq = blk(seq, groups, pad)
        delta = self.dec_out(self.dec_ln(seq[:, 1:])).float()
        x_hat = start.float()[:, None] + delta                            # predict motion relative to the start pose
        return torch.cat([start.float()[:, None], x_hat[:, 1:]], 1)

    def forward(self, x, cond, start, mask=None, generator=None):
        g = self.groups(cond, start)
        mu, logvar = self.encode(x, g, mask)
        eps = torch.randn(mu.shape, device=mu.device, generator=generator)
        z = mu + (0.5 * logvar).exp() * eps                               # reparameterisation
        return self.decode(z, g, start, x.shape[1], mask), mu, logvar

    @torch.no_grad()
    def sample(self, cond, start, L, mask=None, temperature=1.0, generator=None):
        z = torch.randn(start.shape[0], self.latent, device=start.device, generator=generator) * temperature
        return self.decode(z, self.groups(cond, start), start, L, mask)


def cvae_loss(model, x0, cond, mask, beta, w_vel=1.0, generator=None):
    """
    reconstruction MSE on the real frames + w_vel * velocity MSE + beta * KL( N(mu, exp(logvar)) || N(0, I) ) (kl term is summed and averaged over the batch)
    """
    x_hat, mu, logvar = model(x0, cond, x0[:, 0], mask, generator=generator)
    w = mask[..., None].expand_as(x0)
    l_x = ((x_hat - x0) ** 2 * w).sum() / w.sum().clamp(min=1)
    wv = w[:, 1:] * w[:, :-1]
    dv = (x_hat[:, 1:] - x_hat[:, :-1]) - (x0[:, 1:] - x0[:, :-1])
    l_v = (dv ** 2 * wv).sum() / wv.sum().clamp(min=1)
    kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(-1).mean()
    return l_x + w_vel * l_v + beta * kl, {"x0": l_x.detach(), "vel": l_v.detach(), "kl": kl.detach()}
