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
               project=None, n_project=0, xguide=None,
               progress=False):
        """model(x_t, t, cond, drop) -> x0.  known/known_mask: [B,L,D] values + 0/1 mask to impute.
        guide(x0) -> scalar cost per batch (sum), its gradient w.r.t. x_t steers the sample.
        project(x0) -> x0: physics projection applied to the denoised estimate on the last n_project steps (PhysDiff:
        a few consecutive projections at the end of sampling work best; earlier ones push away from the data)."""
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
                g = None
                if guide is not None and guide_scale > 0:
                    g = torch.autograd.grad(guide(x0).sum(), x)[0]
            x0 = x0.detach()
            if xguide is not None:  # phase-aware interaction guidance on the denoised estimate (noise level i / T)
                with torch.enable_grad():
                    x0 = xguide(x0, i / self.T).detach()
                if known is not None:
                    x0 = (1 - known_mask) * x0 + known_mask * known
            if project is not None and i < n_project:  # PhysDiff-style projection on the last consecutive steps
                with torch.enable_grad():
                    x0 = project(x0).detach()
                if known is not None:
                    x0 = (1 - known_mask) * x0 + known_mask * known
            mean = self._g(self.c0, t, x) * x0 + self._g(self.ct, t, x) * x.detach()
            if g is not None:
                mean = mean - guide_scale * self._g(self.post_var, t, x) * g
            x = mean.detach()
            if i > 0:
                x = x + (0.5 * self._g(self.post_logvar, t, x)).exp() * torch.randn_like(x)
            if progress and i % 100 == 0:
                print(f"  step {i}", flush=True)
        if known is not None:
            x = (1 - known_mask) * x + known_mask * known
        return x


class FlowMatching:
    """Rectified-flow / flow matching (Lipman 2023, Liu 2023) with the same x0-predicting network.

    x_tau = (1 - tau) x0 + tau * eps,  tau in (0, 1]  (tau = 1 is pure noise).  Training noise levels are the
    discrete t = 0..T-1 with tau = (t + 1) / T, so the network's timestep embedding and the physics ramp (small t =
    almost clean) keep their meaning.  The network still predicts x0 (all geometry / physics losses act on it); the
    velocity is implied:  v = (x_tau - x0_hat) / tau.  Sampling integrates the ODE with Euler steps from tau = 1 to 0
    in `n_steps` (default 50 instead of 400 ancestral DDPM steps):  x_next = x0_hat + tau_next / tau * (x - x0_hat).
    """
    def __init__(self, T=1000, n_steps=50):
        self.T, self.n_steps = T, n_steps

    def tau(self, t):
        return (t.float() + 1) / self.T

    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        s = self.tau(t).view(-1, *([1] * (x0.dim() - 1)))
        return (1 - s) * x0 + s * noise

    @torch.no_grad()
    def sample(self, model, cond, shape, mask=None, known=None, known_mask=None, cfg=1.0, guide=None, guide_scale=0.0,
               project=None, n_project=0, xguide=None, progress=False, n_steps=None):
        dev = next(model.parameters()).device
        n = n_steps or self.n_steps
        idx = torch.linspace(self.T - 1, 0, n).round().long().unique_consecutive().tolist()
        x = torch.randn(shape, device=dev)
        if known is not None:
            cond = {**cond, "known_mask": known_mask}
        for k, i in enumerate(idx):
            t = torch.full((shape[0],), i, device=dev, dtype=torch.long)
            tau = (i + 1) / self.T
            tau_next = (idx[k + 1] + 1) / self.T if k + 1 < len(idx) else 0.0
            if known is not None:
                x = (1 - known_mask) * x + known_mask * known
            with torch.enable_grad() if guide is not None and guide_scale > 0 else torch.no_grad():
                if guide is not None and guide_scale > 0:
                    x = x.detach().requires_grad_(True)
                x0 = model(x, t, cond, drop=False, mask=mask)
                if cfg != 1.0:
                    xu = model(x, t, cond, drop=True, mask=mask)
                    x0 = xu + cfg * (x0 - xu)
                if known is not None:
                    x0 = (1 - known_mask) * x0 + known_mask * known
                g = torch.autograd.grad(guide(x0).sum(), x)[0] if guide is not None and guide_scale > 0 else None
            x0, x = x0.detach(), x.detach()
            if g is not None:
                x0 = x0 - guide_scale * tau * g
            if xguide is not None:
                with torch.enable_grad():
                    x0 = xguide(x0, tau).detach()
                if known is not None:
                    x0 = (1 - known_mask) * x0 + known_mask * known
            if project is not None and k >= len(idx) - n_project:   # PhysDiff: last consecutive steps
                with torch.enable_grad():
                    x0 = project(x0).detach()
                if known is not None:
                    x0 = (1 - known_mask) * x0 + known_mask * known
            x = x0 + (tau_next / tau) * (x - x0)                     # Euler step of the implied velocity
            if progress and k % 10 == 0:
                print(f"  step {k}/{len(idx)}", flush=True)
        if known is not None:
            x = (1 - known_mask) * x + known_mask * known
        return x


def make(args):
    """Build the generative process from a train-config dict (old configs have no 'objective' -> DDPM)."""
    if args.get("objective", "ddpm") == "fm":
        return FlowMatching(args["T"], args.get("fm_steps", 50))
    return Diffusion(args["T"])
