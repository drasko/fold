"""JEPA losses: the collapse regularisers SIGReg and VISReg, the V1 squared-error loss, the V2
energy loss, and target alignment.

SIGReg is written from the equations in the LeJEPA paper (arXiv 2511.08544), not from its
official code, which is licensed for non-commercial use only. VISReg is written from the
equations in arXiv 2606.02572, whose code licence is not stated.
"""

from __future__ import annotations

import torch


def sigreg(
    x: torch.Tensor,
    num_slices: int = 256,
    n_points: int = 17,
    t_max: float = 5.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sketched isotropic Gaussian regulariser.

    Projects samples onto random unit directions a and measures, for each projection, the
    weighted squared distance between its empirical characteristic function and that of N(0, 1):

        mean_a  ∫ |E_b exp(i t aᵀz_b) - exp(-t²/2)|² exp(-t²/2) dt

    It is zero when the samples are isotropic standard normal and grows as they collapse.
    x: [..., D]; all leading dimensions are treated as samples.
    """
    x = x.reshape(-1, x.shape[-1]).float()
    D = x.shape[-1]
    A = torch.randn(D, num_slices, device=x.device, generator=generator)
    A = A / A.norm(dim=0, keepdim=True)
    t = torch.linspace(-t_max, t_max, n_points, device=x.device)
    xt = (x @ A).unsqueeze(-1) * t  # [N, M, P]
    re, im = torch.cos(xt).mean(0), torch.sin(xt).mean(0)  # empirical CF, [M, P]
    phi = torch.exp(-0.5 * t**2)  # CF of N(0, 1), also used as the weight
    err = ((re - phi) ** 2 + im**2) * phi
    return torch.trapezoid(err, t, dim=-1).mean()


def visreg(
    x: torch.Tensor,
    num_slices: int = 256,
    generator: torch.Generator | None = None,
    w_scale: float = 1.0,
    w_shape: float = 1.0,
    w_center: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Variance-Invariance-Sketching regulariser (VISReg, arXiv 2606.02572), without its
    invariance (prediction) term, which Fold's JEPA losses provide.

    Three terms, so scale and shape are controlled separately:
      scale:  mean_j (1 - σ_j)²                       per-dimension spread near 1
      shape:  mean_{k,i} (sort(z̃ w_k)_i - q_i)²       sliced 2-Wasserstein distance to N(0, 1),
              where z̃ = (x - μ) / sg(σ), w_k are random unit directions and
              q_i = Φ⁻¹(i / (N + 1)) are standard normal quantiles
      center: ||μ||²
    The paper's motivation: SIGReg's gradient shrinks as embeddings collapse, while the scale
    term pushes back hardest exactly then. The shape term uses the mean over samples and slices,
    as in the paper's Algorithm 1 (its Eq. 5 sums over samples instead).
    x: [..., D]; all leading dimensions are treated as samples.
    """
    x = x.reshape(-1, x.shape[-1]).float()
    N, D = x.shape
    mu = x.mean(0)
    xc = x - mu
    sigma = (xc.pow(2).mean(0) + eps).sqrt()
    scale = (1 - sigma).pow(2).mean()
    z = xc / sigma.detach()
    W = torch.randn(D, num_slices, device=x.device, generator=generator)
    W = W / W.norm(dim=0, keepdim=True)
    proj = (z @ W).sort(dim=0).values  # [N, K]
    u = torch.arange(1, N + 1, device=x.device, dtype=x.dtype) / (N + 1)
    q = torch.special.ndtri(u)  # standard normal quantiles
    shape = (proj - q[:, None]).pow(2).mean()
    center = mu.pow(2).sum()
    return w_scale * scale + w_shape * shape + w_center * center


REGULARISERS = {"sigreg": sigreg, "visreg": visreg}


def regularise(kind: str, x: torch.Tensor, num_slices: int, generator: torch.Generator | None) -> torch.Tensor:
    """Apply the chosen collapse regulariser ("sigreg" or "visreg")."""
    try:
        fn = REGULARISERS[kind]
    except KeyError:
        raise ValueError(f"unknown regulariser {kind!r}; choose from {sorted(REGULARISERS)}") from None
    return fn(x, num_slices=num_slices, generator=generator)


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """V1. pred: [..., 1, D] (one sample), target: [..., D]."""
    return ((pred.squeeze(-2) - target) ** 2).mean()


def energy_loss(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """V2. Energy score with exponent 1. samples: [..., N, D], target: [..., D], N >= 2.

        (2/N) Σ_n ||ẑ_n - z||  -  1/(N(N-1)) Σ_{n≠m} ||ẑ_n - ẑ_m||

    The first term pulls samples to the target; the second keeps them apart, so a predictor
    facing several valid targets spreads its samples over them instead of averaging.
    The result is divided by √D so that its size, and the right loss weight, do not depend on
    the latent width (distances between normalised D-dimensional vectors grow like √D).
    """
    N = samples.shape[-2]
    if N < 2:
        raise ValueError("the energy loss needs at least two samples")
    samples, target = samples.float(), target.float()
    fidelity = (samples - target.unsqueeze(-2)).pow(2).sum(-1).clamp_min(1e-12).sqrt().mean(-1)
    sq = samples.pow(2).sum(-1)
    d2 = sq.unsqueeze(-1) + sq.unsqueeze(-2) - 2 * samples @ samples.transpose(-1, -2)
    off_diag = ~torch.eye(N, dtype=torch.bool, device=samples.device)
    spread = d2.clamp_min(1e-12).sqrt().masked_select(off_diag).view(*d2.shape[:-2], -1).mean(-1)
    return (2 * fidelity - spread).mean() / samples.shape[-1] ** 0.5


def horizon_pairs(h: torch.Tensor, z: torch.Tensor, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Align core states with their targets.

    h_b has seen blocks 0..b-1, so at horizon j it predicts block b + j - 1.
    Returns (states, detached targets), both [B, n - j + 1, D].
    """
    s = horizon - 1
    n = h.shape[1]
    return h[:, : n - s], z[:, s:].detach()


@torch.no_grad()
def collapse_stats(z: torch.Tensor) -> dict[str, float]:
    """Monitoring values from plan section 6.1: mean per-dimension variance and effective rank."""
    x = z.reshape(-1, z.shape[-1]).float()
    x = x - x.mean(0)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp_min(1e-12)
    eff_rank = torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()
    return {"z_var": x.var(0).mean().item(), "z_eff_rank": eff_rank, "z_dim": x.shape[-1]}
