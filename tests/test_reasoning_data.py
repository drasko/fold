"""Reasoning data generators and checkers (plan section 7.2, work package R.1)."""

from __future__ import annotations

import re

import pytest

from fold.data.reasoning import arithmetic, deduction
from fold.data.reasoning.cli import generate_all
from fold.data.reasoning.common import (
    SPLITS,
    LazyProblems,
    Problem,
    assert_no_overlap,
    read_jsonl,
    write_jsonl,
)

N = 400


@pytest.fixture(scope="module")
def arith() -> dict[tuple[str, str], list[Problem]]:
    return {(o, s): arithmetic.generate(N, s, o, seed=0) for o in arithmetic.ORDERS for s in SPLITS}


@pytest.fixture(scope="module")
def deduc() -> dict[str, list[Problem]]:
    return {s: deduction.generate(N, s, seed=0) for s in SPLITS}


def test_determinism() -> None:
    for order in arithmetic.ORDERS:
        a = arithmetic.generate(50, "train", order, seed=3)
        assert a == arithmetic.generate(50, "train", order, seed=3)
        assert a != arithmetic.generate(50, "train", order, seed=4)
    assert deduction.generate(50, "test_ood1", seed=3) == deduction.generate(50, "test_ood1", seed=3)


def test_fixed_and_free_share_problem_text(arith) -> None:
    for s in SPLITS:
        assert [p.problem for p in arith["fixed", s]] == [p.problem for p in arith["free", s]]


def test_jsonl_round_trip(tmp_path, arith, deduc) -> None:
    probs = arith["free", "train"][:20] + deduc["train"][:20]
    write_jsonl(tmp_path / "x.jsonl", probs)
    assert read_jsonl(tmp_path / "x.jsonl") == probs
    lazy = LazyProblems(tmp_path / "x.jsonl")
    assert len(lazy) == len(probs) and [lazy[i] for i in range(len(lazy))] == probs


def test_arithmetic_reference_steps_pass(arith) -> None:
    for problems in arith.values():
        for p in problems:
            assert arithmetic.check_steps(p, p.steps), p
            assert arithmetic.check_answer(p, p.answer)
            assert len(p.steps) == p.depth
            assert p.steps[-1].startswith(p.meta["target"] + " = ")
            assert p.steps[-1].endswith(f"= {p.answer}")
            assert all(0 <= v < arithmetic.MODULUS for v in p.meta["values"].values())
            assert len(p.meta["distractors"]) >= 1
            # Every reference step is among the valid next steps at its position.
            assert all(s in vn for s, vn in zip(p.steps, p.meta["valid_next"], strict=True))


def test_free_order_has_alternatives(arith) -> None:
    for s in SPLITS:
        for p in arith["free", s]:
            if p.depth >= 3:
                assert max(len(v) for v in p.meta["valid_next"]) > 1
                assert p.meta["n_orders"] > 1
        for p in arith["fixed", s]:
            assert all(len(v) == 1 for v in p.meta["valid_next"])


def test_free_order_varies(arith) -> None:
    # Free order is not just the canonical order.
    differ = sum(a.steps != b.steps for a, b in zip(arith["fixed", "train"], arith["free", "train"]))
    assert differ > N // 10


def test_arithmetic_checker_accepts_any_valid_order(arith) -> None:
    pairs = [(f, q) for f, q in zip(arith["fixed", "train"], arith["free", "train"]) if f.meta["n_orders"] > 1]
    assert len(pairs) > N // 4
    for fixed, free in pairs[:100]:
        alt = _another_order(fixed)
        assert alt != fixed.steps
        assert arithmetic.check_steps(free, alt)
        assert arithmetic.check_steps(free, fixed.steps)
        assert arithmetic.check_steps(fixed, alt, any_order=True)
        assert not arithmetic.check_steps(fixed, alt)  # fixed order demands the canonical one


def _another_order(p: Problem) -> list[str]:
    """A valid order built greedily preferring the largest available name.

    The canonical order prefers the smallest name, so the two differ whenever more than
    one order exists.
    """
    defs, done, out = p.meta["defs"], set(), []
    needed = set(p.meta["needed"])
    by_var = {s.split(" = ")[0]: s for s in p.steps}
    while len(out) < len(needed):
        avail = [v for v in needed - done if all(o not in defs or o in done for o in defs[v][::2])]
        v = max(avail)
        done.add(v)
        out.append(by_var[v])
    return out


def test_arithmetic_checker_rejects_bad_steps(arith) -> None:
    for p in arith["free", "train"][:100]:
        # Wrong value in one step.
        i = len(p.steps) // 2
        bad = list(p.steps)
        head, val = bad[i].rsplit(" = ", 1)
        bad[i] = f"{head} = {(int(val) + 1) % arithmetic.MODULUS}"
        assert not arithmetic.check_steps(p, bad)
        # Target computed first: uses a variable before it is computed.
        assert not arithmetic.check_steps(p, [p.steps[-1]] + p.steps[:-1])
        # Missing step, extra distractor step, wrong answer.
        assert not arithmetic.check_steps(p, p.steps[1:])
        d = p.meta["distractors"][0]
        extra = f"{d} = {' '.join(p.meta['defs'][d])} = {p.meta['values'][d]}"
        assert not arithmetic.check_steps(p, [extra] + p.steps)
        assert not arithmetic.check_answer(p, str((int(p.answer) + 1) % 100))


def test_depth_ranges(arith, deduc) -> None:
    for (_, s), problems in arith.items():
        lo, hi = arithmetic.DEPTHS[s]
        depths = {p.depth for p in problems}
        assert min(depths) == lo and max(depths) == hi
    for s, problems in deduc.items():
        lo, hi = deduction.DEPTHS[s]
        depths = {p.depth for p in problems}
        assert min(depths) == lo and max(depths) == hi
    assert arithmetic.DEPTHS == {"train": (2, 6), "test_id": (2, 6), "test_ood1": (7, 9), "test_ood2": (10, 14)}
    assert deduction.DEPTHS == {"train": (1, 3), "test_id": (1, 3), "test_ood1": (4, 5), "test_ood2": (6, 8)}


def test_no_train_test_overlap(arith, deduc) -> None:
    for o in arithmetic.ORDERS:
        for s in SPLITS[1:]:
            assert_no_overlap(arith[o, "train"], arith[o, s])
    for s in SPLITS[1:]:
        assert_no_overlap(deduc["train"], deduc[s])
    with pytest.raises(AssertionError):
        assert_no_overlap(deduc["train"], deduc["train"][:1])


def test_disjoint_pools(arith, deduc) -> None:
    assert not set(arithmetic.TRAIN_NAMES) & set(arithmetic.TEST_NAMES)
    assert not set(arithmetic.TRAIN_CONSTS) & set(arithmetic.TEST_CONSTS)
    assert not set(deduction.TRAIN_WORDS) & set(deduction.TEST_WORDS)
    assert not set(deduction.TRAIN_ENTITIES) & set(deduction.TEST_ENTITIES)
    # And the generated text actually uses only the right pool.
    for (_, s), problems in arith.items():
        names = set(arithmetic.TRAIN_NAMES if s == "train" else arithmetic.TEST_NAMES)
        consts = set(arithmetic.TRAIN_CONSTS if s == "train" else arithmetic.TEST_CONSTS)
        for p in problems[:100]:
            body = p.problem.removeprefix(f"Mod {arithmetic.MODULUS}. ")
            assert set(re.findall(r"\b[a-z]{2}\b", body)) <= names
            assert {int(c) for c in re.findall(r"\b\d+\b", body)} <= consts
    for s, problems in deduc.items():
        words = set(deduction.TRAIN_WORDS if s == "train" else deduction.TEST_WORDS)
        ents = set(deduction.TRAIN_ENTITIES if s == "train" else deduction.TEST_ENTITIES)
        for p in problems[:100]:
            assert p.meta["entity"] in ents
            used = {r["src"] for r in p.meta["rules"]} | {r["dst"] for r in p.meta["rules"] if "dst" in r}
            assert used <= words


def test_deduction_reference_steps_pass(deduc) -> None:
    for problems in deduc.values():
        for p in problems:
            assert deduction.check_steps(p, p.steps), p
            assert deduction.check_answer(p, p.answer)
            assert deduction.solve(p) == p.answer
            assert len(p.steps) == p.depth


def test_deduction_balanced(deduc) -> None:
    for problems in deduc.values():
        frac = sum(p.answer == "True" for p in problems) / len(problems)
        assert abs(frac - 0.5) <= 0.05
        assert {p.answer for p in problems} == {"True", "False"}


def test_deduction_checker_rejects_bad_steps(deduc) -> None:
    for p in deduc["test_ood1"][:100]:
        # Wrong final polarity.
        last = p.steps[-1]
        flipped = last.replace(" is not ", " is ") if " is not " in last else last.replace(" is ", " is not ")
        assert not deduction.check_steps(p, p.steps[:-1] + [flipped])
        # Wrong category in an intermediate step.
        absent = next(w for w in deduction.TEST_WORDS if w not in p.problem)
        bad = [f"{p.meta['entity']} is a {absent}."] + p.steps[1:]
        assert not deduction.check_steps(p, bad)
        # Invalid order: final inference before the chain reaches its category.
        assert not deduction.check_steps(p, [p.steps[-1]] + p.steps[:-1])
        # Skipping a hop.
        assert not deduction.check_steps(p, p.steps[1:])
        wrong = "False" if p.answer == "True" else "True"
        assert not deduction.check_answer(p, wrong)


def test_generation_is_fast() -> None:
    import time

    t = time.perf_counter()
    arithmetic.generate(10_000, "train", "free", seed=1)
    deduction.generate(10_000, "train", seed=1)
    assert time.perf_counter() - t < 20


def test_cli(tmp_path) -> None:
    written = generate_all(tmp_path, seed=0, n_train=30, n_test=10)
    assert len(written) == 12
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(written)
    assert written["arithmetic_free_train.jsonl"] == 30
    assert len(read_jsonl(tmp_path / "deduction_fixed_test_ood2.jsonl")) == 10
