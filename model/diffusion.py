"""Gaussian diffusion for motion (x0-prediction), following DiffH2O / MDM conventions.

* cosine beta schedule (Nichol & Dhariwal 2021), T = 400 by default (DiffH2O Table 6)
* the network predicts the clean sample x0 (DiffH2O interaction model, MDM): smoother motion than eps-prediction
* ancestral sampling with the fixed small posterior variance  beta~_t = (1 - abar_{t-1}) / (1 - abar_t) * beta_t
* classifier-free guidance on x0:  x0 = x0_uncond + s * (x0_cond - x0_uncond)
* imputation ("inpainting", DiffH2O subsequence imputing): after every denoising step the known part of x0
  (e.g. the human + object streams) is written back, so the model completes the unknown part (e.g. the robot)
* optional guidance: a differentiable cost on x0 whose gradient shifts the posterior mean (classifier guidance)
"""
import math
import torch


def cosine_betas(T, s=0.008):
    f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2  # noqa: E731
    return torch.tensor([min(1 - f(t + 1) / f(t), 0.999) for t in range(T)], dtype=torch.float64)


class Diffusion:
    def __init__(self, T=400):
        self.T = T
        b = cosine_betas(T); a = 1 - b; ab = torch.cumprod(a, 0); ab_prev = torch.cat([torch.ones(1, dtype=b.dtype), ab[:-1]])
        f = lambda x: x.float()  # noqa: E731
        self.betas, self.abar = f(b), f(ab)
        self.sqrt_ab, self.sqrt_1mab = f(ab.sqrt()), f((1 - ab).sqrt())
        self.post_var = f(b * (1 - ab_prev) / (1 - ab))
        self.post_logvar = f(torch.log(torch.cat([self.post_var[1:2].double(), (b * (1 - ab_prev) / (1 - ab))[1:]])))
        self.c0 = f(b * ab_prev.sqrt() / (1 - ab))            # posterior mean = c0 * x0 + ct * xt
        self.ct = f((1 - ab_prev) * a.sqrt() / (1 - ab))

    def _g(self, v, t, x):
        return v.to(x.device)[t].view(-1, *([1] * (x.dim() - 1)))

    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        return self._g(self.sqrt_ab, t, x0) * x0 + self._g(self.sqrt_1mab, t, x0) * noise

    @torch.no_grad()
    def sample(self, model, cond, shape, mask=None, known=None, known_mask=None, cfg=1.0, guide=None, guide_scale=0.0,
               progress=False):
        """model(x_t, t, cond, drop) -> x0.  known/known_mask: [B,L,D] values + 0/1 mask to impute.
        guide(x0) -> scalar cost per batch (sum), its gradient w.r.t. x_t steers the sample."""
        dev = next(model.parameters()).device
        x = torch.randn(shape, device=dev)
        if known is not None:
            cond = {**cond, "known_mask": known_mask}  # the network sees which agents / frames are given
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=dev, dtype=torch.long)
            if known is not None:
                x = (1 - known_mask) * x + known_mask * known  # given parts enter clean (as in training)
            with torch.enable_grad() if guide is not None and guide_scale > 0 else torch.no_grad():
                if guide is not None and guide_scale > 0:
                    x = x.detach().requires_grad_(True)
                x0 = model(x, t, cond, drop=False, mask=mask)
                if cfg != 1.0:
                    xu = model(x, t, cond, drop=True, mask=mask)
                    x0 = xu + cfg * (x0 - xu)
                if known is not None:
                    x0 = (1 - known_mask) * x0 + known_mask * known
                mean = self._g(self.c0, t, x) * x0 + self._g(self.ct, t, x) * x
                if guide is not None and guide_scale > 0:
                    g = torch.autograd.grad(guide(x0).sum(), x)[0]
                    mean = mean - guide_scale * self._g(self.post_var, t, x) * g
            x = mean.detach()
            if i > 0:
                x = x + (0.5 * self._g(self.post_logvar, t, x)).exp() * torch.randn_like(x)
            if progress and i % 100 == 0:
                print(f"  step {i}", flush=True)
        if known is not None:
            x = (1 - known_mask) * x + known_mask * known
        return x
