"""Trainer tests: resuming must reproduce an uninterrupted run (plan task 0.3)."""

import json

import numpy as np
import pytest
import torch

from fold.train import train


@pytest.fixture
def shards(tmp_path):
    rng = np.random.default_rng(0)
    for name in ("train", "val"):
        rng.integers(0, 61, size=20_000, dtype=np.uint16).tofile(tmp_path / f"{name}.bin")
    return tmp_path


def config(shards, out, steps, objective=None):
    return {
        "out_dir": str(out),
        "seed": 3,
        "device": "cpu",
        "model": {"kind": "compressed", "vocab": 61, "k": 4, "d_tok": 32, "enc_layers": 1, "dec_layers": 1,
                  "d_core": 32, "core_layers": 1, "head_dim": 16, "lookup_dim": 8, "max_len": 64},
        "objective": objective,
        "data": {"train": str(shards / "train.bin"), "val": str(shards / "val.bin"), "seq_len": 32,
                 "eval_batches": 2},
        "optim": {"lr": 3e-3, "warmup": 2, "steps": steps, "batch_size": 4},
        "log_every": 1,
        "eval_every": 3,
        "ckpt_every": 3,
    }


def losses(out):
    return [json.loads(line)["loss"] for line in (out / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("objective", [None, {"jepa": {"form": "mse", "weight": 0.1, "horizons": [1, 2]},
                                              "sigreg": {"weight": 0.1, "slices": 16}},
                                       {"mtp": {"weight": 0.5, "horizons": [2, 3]}},
                                       {"jepa": {"form": "mse", "weight": 0.1, "horizons": [1]},
                                        "visreg": {"weight": 0.1, "slices": 16}},
                                       {"jepa": {"form": "energy", "weight": 0.1, "horizons": [1], "samples": 4,
                                                 "noise_dim": 8}}])
def test_resume_matches_uninterrupted_run(shards, tmp_path, objective):
    torch.use_deterministic_algorithms(True)
    full = tmp_path / "full"
    train(config(shards, full, 6, objective))
    part = tmp_path / "part"
    train(config(shards, part, 3, objective))
    train(config(shards, part, 6, objective), resume=True)
    np.testing.assert_allclose(losses(part), losses(full), rtol=1e-6)
    record = json.loads((part / "run.json").read_text())
    assert record["tokens"] == 6 * 4 * 32 and record["final"]["step"] == 6


def test_gradient_accumulation_resumes_and_counts_tokens(shards, tmp_path):
    torch.use_deterministic_algorithms(True)
    cfg = lambda out, steps: {**config(shards, out, steps), "optim": {**config(shards, out, steps)["optim"], "accum": 2}}
    train(cfg(tmp_path / "full", 6))
    train(cfg(tmp_path / "part", 3))
    train(cfg(tmp_path / "part", 6), resume=True)
    np.testing.assert_allclose(losses(tmp_path / "part"), losses(tmp_path / "full"), rtol=1e-6)
    assert json.loads((tmp_path / "part" / "run.json").read_text())["tokens"] == 6 * 2 * 4 * 32
