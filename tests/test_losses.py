"""Loss tests (plan section 11): SIGReg, the energy loss, and the two-mode toy problem."""

import torch

from fold.losses.jepa import energy_loss, mse_loss, sigreg, visreg
from fold.models.predictor import Predictor


def test_sigreg_small_for_gaussian_large_for_collapsed():
    g = torch.Generator().manual_seed(0)
    normal = torch.randn(4096, 64, generator=g)
    collapsed = torch.randn(4096, 1, generator=g).expand(4096, 64).contiguous()  # rank one
    squashed = 0.1 * torch.randn(4096, 64, generator=g)  # right shape, wrong scale
    s_normal = sigreg(normal, generator=torch.Generator().manual_seed(1))
    s_collapsed = sigreg(collapsed, generator=torch.Generator().manual_seed(1))
    s_squashed = sigreg(squashed, generator=torch.Generator().manual_seed(1))
    assert s_normal < 1e-3
    assert s_collapsed > 20 * s_normal
    assert s_squashed > 20 * s_normal


def test_visreg_small_for_gaussian_large_for_collapsed():
    g = torch.Generator().manual_seed(0)
    normal = torch.randn(4096, 64, generator=g)
    collapsed = torch.randn(4096, 1, generator=g).expand(4096, 64).contiguous()
    squashed = 0.1 * torch.randn(4096, 64, generator=g)
    v = {k: visreg(x, generator=torch.Generator().manual_seed(1)) for k, x in
         [("normal", normal), ("collapsed", collapsed), ("squashed", squashed)]}
    assert v["normal"] < 0.05
    assert v["collapsed"] > 5 * v["normal"] and v["squashed"] > 5 * v["normal"]


def test_visreg_keeps_its_gradient_near_collapse():
    """The reason to prefer VISReg (arXiv 2606.02572): SIGReg's gradient vanishes as embeddings
    shrink towards a point, VISReg's does not."""
    x = (0.01 * torch.randn(2048, 64, generator=torch.Generator().manual_seed(3))).requires_grad_(True)
    grads = {}
    for fn in (sigreg, visreg):
        x.grad = None
        fn(x, generator=torch.Generator().manual_seed(9)).backward()
        grads[fn.__name__] = x.grad.norm().item()
    assert grads["visreg"] > 100 * grads["sigreg"], grads


def test_energy_loss_prefers_true_distribution_to_its_mean():
    """Targets are ±1 with equal probability. Sampling both modes must score better than the mean."""
    g = torch.Generator().manual_seed(0)
    target = torch.where(torch.rand(2000, 1, generator=g) < 0.5, -1.0, 1.0).expand(2000, 4)
    true_samples = torch.where(torch.rand(2000, 8, 1, generator=g) < 0.5, -1.0, 1.0).expand(2000, 8, 4)
    mean_samples = torch.zeros(2000, 8, 4)
    assert energy_loss(true_samples, target) < energy_loss(mean_samples, target) - 0.1


def test_energy_loss_gradients_are_finite_when_samples_coincide():
    s = torch.zeros(3, 4, 5, requires_grad=True)
    energy_loss(s, torch.ones(3, 5)).backward()
    assert torch.isfinite(s.grad).all()


def train_toy(noise_dim: int, steps: int = 600) -> torch.Tensor:
    """Fit a predictor to a target that is +v or -v at random, given an uninformative input."""
    torch.manual_seed(0)
    d = 8
    v = torch.ones(d) / d**0.5 * 2
    pred = Predictor(d, max_horizon=1, noise_dim=noise_dim, hidden_mult=4)
    opt = torch.optim.Adam(pred.parameters(), lr=3e-3)
    h = torch.zeros(256, d)
    for _ in range(steps):
        sign = torch.where(torch.rand(256, 1) < 0.5, -1.0, 1.0)
        target = sign * v
        if noise_dim:
            loss = energy_loss(pred(h, 1, n_samples=8), target)
        else:
            loss = mse_loss(pred(h, 1), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = pred(torch.zeros(1, d), 1, n_samples=512 if noise_dim else 1)[0]
    return out @ v / (v @ v)  # coordinate along the mode axis: ±1 at the modes, 0 at the mean


def test_v1_averages_and_v2_recovers_both_modes():
    v1 = train_toy(noise_dim=0)
    assert v1.abs().max() < 0.2, "the deterministic predictor should sit at the mean"
    v2 = train_toy(noise_dim=8)
    near_plus = ((v2 - 1).abs() < 0.3).float().mean()
    near_minus = ((v2 + 1).abs() < 0.3).float().mean()
    assert near_plus > 0.3 and near_minus > 0.3, f"modes: +{near_plus:.2f} -{near_minus:.2f}"
