"""Causality and size tests (plan section 11)."""

import pytest
import torch

from fold.models import compressed, token
from fold.models.compressed import CompressedConfig, CompressedLM
from fold.models.token import TokenConfig, TokenLM

V = 97


def tiny_compressed(k: int, lookup: bool, window: int = 128) -> CompressedLM:
    torch.manual_seed(0)
    cfg = CompressedConfig(
        vocab=V, k=k, d_tok=32, enc_layers=1, dec_layers=2, d_core=48, core_layers=2,
        head_dim=16, window=window, lookup=lookup, lookup_dim=16, max_len=64,
    )
    return CompressedLM(cfg).eval()


def tiny_token() -> TokenLM:
    torch.manual_seed(0)
    return TokenLM(TokenConfig(vocab=V, d=32, layers=2, head_dim=16, max_len=64)).eval()


def assert_causal(model, T: int, positions) -> None:
    g = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, V, (2, T), generator=g)
    with torch.no_grad():
        base = model(tokens)["logp"]
        for j in positions:
            changed = tokens.clone()
            changed[:, j] = (changed[:, j] + 1 + torch.randint(0, V - 1, (2,), generator=g)) % V
            out = model(changed)["logp"]
            # Position i predicts token i from tokens before i, so positions 0..j must not move.
            assert torch.allclose(out[:, : j + 1], base[:, : j + 1], atol=1e-5), f"leak from token {j}"
            if j + 1 < T:
                assert not torch.allclose(out[:, j + 1 :], base[:, j + 1 :]), "later positions ignore the input"


def test_token_model_is_causal():
    assert_causal(tiny_token(), 32, [0, 5, 16, 31])


@pytest.mark.parametrize("k", [2, 4, 8])
@pytest.mark.parametrize("lookup", [True, False])
def test_compressed_model_is_causal(k, lookup):
    T = 32
    # Check every offset within a block, including block starts and ends.
    positions = sorted({0, k - 1, k, k + 1, T // 2 - 1, T // 2, T - k - 1, T - 1})
    assert_causal(tiny_compressed(k, lookup), T, positions)


def test_compressed_window_is_causal():
    assert_causal(tiny_compressed(4, True, window=6), 32, [3, 9, 20])


def test_jepa_targets_do_not_leak():
    """h_b must not depend on block b or later, otherwise predicting z_b is trivial."""
    model = tiny_compressed(4, True)
    tokens = torch.randint(0, V, (1, 32))
    with torch.no_grad():
        h = model(tokens)["h"]
        changed = tokens.clone()
        changed[:, 12:16] = (changed[:, 12:16] + 1) % V  # block 3
        h2 = model(changed)["h"]
    assert torch.allclose(h[:, :4], h2[:, :4], atol=1e-5)
    assert not torch.allclose(h[:, 4:], h2[:, 4:])


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("name,cfg", [("Fold-S", compressed.FOLD_S), ("Fold-M", compressed.FOLD_M)])
@pytest.mark.parametrize("k", [4, 8])
def test_compressed_sizes_match_plan(name, cfg, k):
    cfg = CompressedConfig(**{**cfg.__dict__, "k": k})
    with torch.device("meta"):
        actual = n_params(CompressedLM(cfg))
    est = compressed.design_params(cfg)
    assert abs(actual - est) / est < 0.03, f"{name} k={k}: {actual / 1e6:.1f}M vs plan {est / 1e6:.1f}M"


@pytest.mark.parametrize("d,layers", [(256, 10), (384, 12), (448, 14), (512, 16), (640, 18), (768, 20)])
def test_token_sizes_match_plan(d, layers):
    cfg = TokenConfig(d=d, layers=layers)
    with torch.device("meta"):
        actual = n_params(TokenLM(cfg))
    est = token.design_params(cfg)
    assert abs(actual - est) / est < 0.03, f"T d={d}: {actual / 1e6:.1f}M vs plan {est / 1e6:.1f}M"
