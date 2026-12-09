"""The reasoning trainer runs end to end for both kinds of model, and resumes exactly."""

import json

import pytest

from fold.data.reasoning.cli import generate_all
from fold.train_reasoning import train


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("reasoning")
    generate_all(d, seed=0, n_train=200, n_test=8)
    return d


def config(data, out, kind, steps):
    model = (
        {"kind": "latent", "d": 32, "layers": 1, "head_dim": 16, "d_step": 32, "enc_layers": 1,
         "dec_layers": 1, "slots": 2, "noise_dim": 4, "max_len": 512, "jitter": 4}
        if kind == "latent"
        else {"kind": "written", "d": 32, "layers": 1, "head_dim": 16, "max_len": 1024}
    )
    return {
        "out_dir": str(out), "seed": 1, "device": "cpu", "threads": 2,
        "data": {"dir": str(data), "task": "arithmetic", "order": "free"},
        "model": model,
        "objective": {"jepa": "energy", "samples": 2, "sigreg_slices": 8} if kind == "latent" else None,
        "optim": {"lr": 1e-3, "warmup": 1, "steps": steps, "batch_size": 4},
        "eval": {"every": 4, "n": 4, "max_steps": 3, "max_new": 30, "n_thoughts": 2},
        "log_every": 1, "ckpt_every": 2,
    }


@pytest.mark.parametrize("kind", ["latent", "written"])
def test_runs_and_evaluates(data, tmp_path, kind):
    record = train(config(data, tmp_path / kind, kind, 4))
    final = record["final"]
    for split in ("test_id", "test_ood1", "test_ood2"):
        assert 0.0 <= final[split]["acc"] <= 1.0
    if kind == "latent":
        assert "thoughts_correct" in final["test_id"]


def test_energy_loss_without_noise_is_rejected(data, tmp_path):
    cfg = config(data, tmp_path / "bad", "latent", 1)
    cfg["model"]["noise_dim"] = 0
    with pytest.raises(ValueError, match="noise_dim"):
        train(cfg)


def test_resume_matches_uninterrupted(data, tmp_path):
    def losses(out):
        return [json.loads(line)["loss"] for line in (out / "metrics.jsonl").read_text().splitlines()]

    cfg = lambda out, steps: {**config(data, out, "latent", steps), "eval": {"every": 1000, "n": 2, "max_steps": 2}}
    train(cfg(tmp_path / "full", 4))
    train(cfg(tmp_path / "part", 2))
    train(cfg(tmp_path / "part", 4), resume=True)
    assert losses(tmp_path / "part") == pytest.approx(losses(tmp_path / "full"), rel=1e-5)


def test_gradient_accumulation_resumes(data, tmp_path):
    def losses(out):
        return [json.loads(line)["loss"] for line in (out / "metrics.jsonl").read_text().splitlines()]

    def cfg(out, steps):
        c = {**config(data, out, "latent", steps), "eval": {"every": 1000, "n": 2, "max_steps": 2}}
        c["optim"] = {**c["optim"], "batch_size": 2, "accum": 2}
        return c

    train(cfg(tmp_path / "full", 4))
    train(cfg(tmp_path / "part", 2))
    train(cfg(tmp_path / "part", 4), resume=True)
    assert losses(tmp_path / "part") == pytest.approx(losses(tmp_path / "full"), rel=1e-5)
