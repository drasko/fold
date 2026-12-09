"""The cost model must reproduce the numbers published in the PRD (section 7.2)."""

import pytest

from fold.eval.cost_model import generic_speedup, prd_table, split_of
from fold.models.compressed import FOLD_M

# (k, q) -> (writing vs plain, writing vs speculative, prompt), as printed in PRD section 7.2
PRD = {
    (4, 1.3): (2.3, 1.2, 2.6),
    (4, 1.5): (2.0, 1.1, 2.3),
    (4, 1.8): (1.7, 1.0, 1.9),
    (8, 1.3): (3.4, 1.8, 4.4),
    (8, 1.5): (3.0, 1.6, 3.8),
    (8, 1.8): (2.5, 1.4, 3.2),
}


def test_fold_m_split():
    s = split_of(FOLD_M)
    assert s.total == pytest.approx(139.0, abs=0.1)
    assert s.per_token / s.total == pytest.approx(0.11, abs=0.005)


@pytest.mark.parametrize("row", prd_table(), ids=lambda r: f"k{r['k']}-q{r['q']}")
def test_prd_table(row):
    plain, spec, prompt = PRD[(row["k"], row["q"])]
    assert round(row["vs_plain"], 1) == pytest.approx(plain, abs=0.051)
    assert round(row["vs_speculative"], 1) == pytest.approx(spec, abs=0.051)
    assert round(row["prompt"], 1) == pytest.approx(prompt, abs=0.051)


def test_decoder_share_caps_speed():
    # PRD: with d = 0.25 speed can never exceed 4x, whatever the compression.
    assert generic_speedup(0.25, 10**9, 1.0) == pytest.approx(4.0, rel=1e-6)
