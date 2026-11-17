import math
import torch

def cosine_betas(T, s=0.008):
    """
    Noise added to each step.
    """
    f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    return torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(T)], dtype=torch.float64)


class Diffusion:

    def __init__(self, T=400):
        self.T = T
        beta = cosine_betas(T)

        f = lambda v: v.float()
        alpha = 1 - beta
        alpha_bar = torch.cumprod(alpha, 0)                                                   # t
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=beta.dtype), alpha_bar[:-1]])    # t-1

        self.abar, self.abar_prev = f(alpha_bar), f(alpha_bar_prev)
        # posterior q(x_{t-1} | x_t, x0): mean = c0 * x0 + ct * x_t, variance = post_var
        self.c0 = f(beta * alpha_bar_prev.sqrt() / (1 - alpha_bar))
        self.ct = f((1 - alpha_bar_prev) * alpha.sqrt() / (1 - alpha_bar))
        self.post_var = f(beta * (1 - alpha_bar_prev) / (1 - alpha_bar))

    @staticmethod
    def _at(values, t, x):
        """
        Pick values[t] for every clip in the batch and shape it so it multiplies a [B, L, D] tensor.
        """
        return values.to(x.device)[t].view(-1, *([1] * (x.dim() - 1)))

    def add_noise(self, x0, t, noise=None):
        """x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) noise"""
        if noise is None:
            noise = torch.randn_like(x0)
        ab = self._at(self.abar, t, x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise   


    def loss(self, model, x0, cond, mask, p_uncond=0.1, w_vel=1.0, generator=None):
        """
        x0 [B, L, D] normalized, mask [B, L] 1 for valid frames.
        Random noise t per clip
        Drop conditions of ~p_uncond of the clips
        loss is mse on the real frames + w_vel * mse on the velocity (x_t - x_{t-1}). This is to punish jitter
        """
        B, dev = len(x0), x0.device
        t = torch.randint(0, self.T, (B,), device=dev, generator=generator)
        drop = torch.rand(B, device=dev, generator=generator) < p_uncond
        noise = torch.randn(x0.shape, device=dev, generator=generator)
        x0_hat = model(self.add_noise(x0, t, noise), t, cond, start=x0[:, 0], mask=mask, drop=drop).float()
        w = mask[..., None].expand_as(x0)                                     # ignore padding frames
        l_x = ((x0_hat - x0) ** 2 * w).sum() / w.sum().clamp(min=1)
        wv = w[:, 1:] * w[:, :-1]                                             # pairs of real frames
        dv = (x0_hat[:, 1:] - x0_hat[:, :-1]) - (x0[:, 1:] - x0[:, :-1])      # difference in velocity
        l_v = (dv ** 2 * wv).sum() / wv.sum().clamp(min=1)                    # velocity loss
        return l_x + w_vel * l_v, {"x0": l_x.detach(), "vel": l_v.detach()}   # dict for logging

    @torch.no_grad()
    def sample(self, model, cond, start, shape, mask=None, cfg=1.0, known=None, gamma=None, sampler="ddpm", generator=None):
        """
        Generate clips from noise.

        params:
        model: the diffusion model
        cond: conditioning information (e.g. object, direction, side, betas)
        start: the known start frame [B, D]
        shape: the shape of the output [B, L, D]
        mask: [B, L] 1 for valid frames, 0 for padding
        cfg: classifier free guidance scale. 1.0 = no guidance, >1.
        known, gamma: [B, L, D] known frames with partial denoising
        sampler: "ddpm" or "renoise"

        returns: [B, L, D] generated clips (normalized) with frame 0 = start
        """
        dev = start.device
        x = torch.randn(shape, device=dev, generator=generator)                 # pure noise
        for i in reversed(range(self.T)):                                       # T-1, T-2, ..., 0
            t = torch.full((shape[0],), i, device=dev, dtype=torch.long)
            x0 = model(x, t, cond, start=start, mask=mask, drop=False).float()
            if cfg != 1.0:
                x0_u = model(x, t, cond, start=start, mask=mask, drop=True).float()
                x0 = x0_u + cfg * (x0 - x0_u)
            if known is not None:
                x0 = (1 - gamma) * x0 + gamma * known

            if i == 0:
                x = x0                                                          # last step: the clean result
            elif sampler == "renoise":
                ab = self._at(self.abar_prev, t, x)
                x = ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn(x.shape, device=dev, generator=generator)    # x = sqrt(abar_prev) x0 + sqrt(1 - abar_prev) noise
            else:
                mean = self._at(self.c0, t, x) * x0 + self._at(self.ct, t, x) * x
                x = mean + self._at(self.post_var, t, x).sqrt() * torch.randn(x.shape, device=dev, generator=generator) # x = mean + sqrt(post_var) * noise
        x[:, 0] = start                                                       
        return x


def start_gamma(shape, device, k=0, p_hard=0.85, p_soft=0.10):
    """
    From HandX, soft weights around frame 0: p_hard at frame 0, falling linearly to p_soft at frame k, 0 after.
    This is used to encourage the model to keep the start frame, but allow some flexibility for the first few frames.
    """
    B, L, D = shape
    g = torch.zeros(L, device=device)
    for f in range(min(k + 1, L)):
        g[f] = p_hard - (p_hard - p_soft) * (f / k if k > 0 else 0.0)
    return g[None, :, None].expand(B, L, D).clone()


def agent_gamma(shape, cols, device, p_hard=0.85):
    """
    Create a gamma mask for a specific agent.
    The agent is kept as known
    """
    B, L, D = shape
    g = torch.zeros(B, L, D, device=device)
    g[:, :, cols] = p_hard
    return g
