"""Shared pieces for the synthetic reasoning tasks (plan section 7.2).

Every generator yields `Problem` records. A record carries the problem text, the written
reasoning steps in the order a solver would write them, the final answer, the depth
(number of steps) and a task-specific `meta` dict with the structured problem that the
checkers use, so checkers never have to parse the problem text.

Determinism: each problem is built from its own `random.Random` seeded with a string
derived from (seed, task, split, index). String seeds are hashed with SHA-512 by the
standard library, so the output does not depend on PYTHONHASHSEED or on the platform.
A side effect is that the fixed- and free-order arithmetic sets share the same problems
(same seed, split and index give the same graph); only the step order differs.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Split name -> role. Training uses the training name pools; every test split uses the
# disjoint test pools.
SPLITS: tuple[str, ...] = ("train", "test_id", "test_ood1", "test_ood2")


@dataclass
class Problem:
    task: str  # "arithmetic" or "deduction"
    problem: str  # the problem text given to the model
    steps: list[str]  # reasoning steps, one short line each, in solving order
    answer: str  # final answer as text
    depth: int  # number of steps needed
    order: str  # "fixed" or "free"
    meta: dict = field(default_factory=dict)  # structured problem for checkers; JSON-safe

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Problem:
        return cls(
            task=d["task"],
            problem=d["problem"],
            steps=list(d["steps"]),
            answer=d["answer"],
            depth=int(d["depth"]),
            order=d["order"],
            meta=dict(d.get("meta", {})),
        )


def write_jsonl(path: str | Path, problems: Iterable[Problem]) -> int:
    """Write problems one JSON object per line. Returns the number written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False, separators=(",", ":")))
            f.write("\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[Problem]:
    with Path(path).open(encoding="utf-8") as f:
        return [Problem.from_dict(json.loads(line)) for line in f if line.strip()]


class LazyProblems:
    """A JSONL split kept as raw bytes, parsed one problem at a time on access.

    A parsed problem with its checker metadata takes several KB as Python objects, so a 100,000-problem
    training set takes about 600 MB parsed but about 70 MB as bytes. Training samples a batch at a
    time, so parsing on access costs little and keeps the job within its memory limit.
    """

    def __init__(self, path: str | Path):
        import numpy as np

        self.data = Path(path).read_bytes()
        ends = np.flatnonzero(np.frombuffer(self.data, dtype=np.uint8) == 10)
        if self.data and not self.data.endswith(b"\n"):
            ends = np.append(ends, len(self.data))
        starts = np.concatenate([[0], ends[:-1] + 1])[: len(ends)]
        keep = ends > starts  # skip blank lines
        self.starts, self.ends = starts[keep], ends[keep]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> Problem:
        return Problem.from_dict(json.loads(self.data[self.starts[i] : self.ends[i]]))


def problem_rng(seed: int, task: str, split: str, index: int) -> random.Random:
    """Independent RNG for one problem; see the module docstring."""
    return random.Random(f"fold-reasoning/{seed}/{task}/{split}/{index}")


def split_pool(items: Sequence[str], test_fraction: float, salt: str) -> tuple[list[str], list[str]]:
    """Partition a name pool into disjoint (train, test) pools.

    The partition is fixed by `salt` and does not depend on the data seed, so every
    dataset ever generated uses the same training and test names.
    """
    items = sorted(set(items))
    random.Random(f"fold-pool/{salt}").shuffle(items)
    n_test = max(1, round(len(items) * test_fraction))
    return sorted(items[n_test:]), sorted(items[:n_test])


def assert_no_overlap(train: Iterable[Problem], test: Iterable[Problem]) -> None:
    """Raise AssertionError if any test problem text also appears in the training set."""
    seen = {p.problem for p in train}
    dup = [p.problem for p in test if p.problem in seen]
    if dup:
        raise AssertionError(f"{len(dup)} test problems appear in training, e.g. {dup[0]!r}")
