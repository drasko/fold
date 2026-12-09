"""Reasoning model tests: no leakage from later steps, and the training loss can fall."""

import pytest
import torch

from fold.data.reasoning import arithmetic
from fold.data.reasoning.encode import collate
from fold.models.reasoning import ReasoningConfig, ReasoningModel, ReasoningObjective


def tiny(noise_dim: int = 0) -> ReasoningModel:
    torch.manual_seed(0)
    cfg = ReasoningConfig(d=64, layers=2, head_dim=32, d_step=64, enc_layers=1, dec_layers=1, slots=2,
                          noise_dim=noise_dim, max_len=512, jitter=0)
    return ReasoningModel(cfg)


def batch(n=4, split="train", seed=0):
    return collate(arithmetic.generate(n=n, split=split, order="fixed", seed=seed))


def block_outputs(model, b):
    """Teacher-forced backbone outputs per block, as in training pass 1."""
    B, K, d = b.x.shape[0], model.cfg.slots, model.cfg.d
    T = int(b.n_steps.max())
    z = model.encoder(b.steps)
    Z = torch.zeros(B, T, K, d).index_put((b.step_owner, b.step_index), z)
    lat = torch.cat([model.begin.expand(B, 1, K, d), Z], dim=1)
    slot_out, _ = model.backbone(b.x, lat, b.n_steps + 1, None)
    return slot_out


def test_block_t_does_not_see_step_t_or_later():
    model = tiny().eval()
    b = batch()
    with torch.no_grad():
        base = block_outputs(model, b)
        t = 1  # change the second step (0-based 1) of problem 0
        i = int(((b.step_owner == 0) & (b.step_index == t)).nonzero()[0])
        b.steps[i, 0] = (b.steps[i, 0] + 1) % 90 + 5
        out = block_outputs(model, b)
    # Block t+1 (0-based index t+1) is the first to receive step t; blocks 0..t predict steps 0..t.
    assert torch.allclose(out[0, : t + 1], base[0, : t + 1], atol=1e-5)
    assert not torch.allclose(out[0, t + 1 :], base[0, t + 1 :])
    assert torch.allclose(out[1:], base[1:], atol=1e-5), "problems must not see each other"


@pytest.mark.parametrize("jepa,noise,reg", [("mse", 0, "sigreg"), ("energy", 8, "sigreg"), ("none", 0, "sigreg"),
                                            ("mse", 0, "visreg")])
def test_training_loss_falls(jepa, noise, reg):
    model = tiny(noise)
    obj = ReasoningObjective(jepa=jepa, samples=4, regulariser=reg, sigreg_slices=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    b = batch(8)
    first = None
    for step in range(25):
        loss, logs = model.losses(b, obj, step)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else logs["loss"]
    assert logs["loss"] < 0.8 * first, (first, logs)


def test_solve_runs_and_reports_steps():
    model = tiny().eval()
    b = batch(3, split="test_ood1")
    out = model.solve(b.x, max_steps=5)
    assert len(out["answers"]) == 3 and all(0 <= n <= 5 for n in out["n_steps"])
    thoughts = model.read_thoughts(out["latents"], out["n_steps"])
    assert [len(t) for t in thoughts] == out["n_steps"]
