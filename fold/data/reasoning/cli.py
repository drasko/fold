"""Generate every reasoning split into a directory.

    python -m fold.data.reasoning.cli --out DIR --seed 0 --n-train 100000 --n-test 2000

Writes {task}_{order}_{split}.jsonl for arithmetic (orders fixed and free) and deduction
(order fixed), with splits train, test_id, test_ood1 and test_ood2, and checks that no
test problem text appears in the matching training set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fold.data.reasoning import arithmetic, deduction
from fold.data.reasoning.common import SPLITS, Problem, assert_no_overlap, write_jsonl


def generate_all(out: Path, seed: int, n_train: int, n_test: int) -> dict[str, int]:
    """Write all files; returns file name -> number of problems."""
    jobs = [(arithmetic, order) for order in arithmetic.ORDERS] + [(deduction, "fixed")]
    written: dict[str, int] = {}
    for module, order in jobs:
        train: list[Problem] = []
        for split in SPLITS:
            n = n_train if split == "train" else n_test
            problems = module.generate(n, split, seed=seed, order=order)
            if split == "train":
                train = problems
            else:
                assert_no_overlap(train, problems)
            name = f"{module.TASK}_{order}_{split}.jsonl"
            written[name] = write_jsonl(out / name, problems)
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--n-test", type=int, default=2_000, help="problems per test split")
    args = ap.parse_args(argv)
    for name, n in generate_all(args.out, args.seed, args.n_train, args.n_test).items():
        print(f"{args.out / name}: {n}")


if __name__ == "__main__":
    main()
