"""Character-level encoding and batching for the reasoning models.

Characters, not subwords: test problems use names never seen in training, and a character
vocabulary lets the model read them without unknown pieces.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .common import Problem

PAD, BOS, EOS, ANS, SEP = 0, 1, 2, 3, 4
_FIRST = 5
CHARS = [chr(c) for c in range(32, 127)]  # printable ASCII
VOCAB = _FIRST + len(CHARS)
_ID = {c: i + _FIRST for i, c in enumerate(CHARS)}


def encode(text: str) -> list[int]:
    try:
        return [_ID[c] for c in text]
    except KeyError as e:
        raise ValueError(f"character {e.args[0]!r} is not in the reasoning vocabulary") from None


def decode(ids: list[int]) -> str:
    return "".join(CHARS[i - _FIRST] for i in ids if i >= _FIRST)


@dataclass
class Batch:
    x: torch.Tensor  # [B, Lx] problem characters, PAD on the right
    steps: torch.Tensor  # [N, Ls] characters of every step of every problem, PAD on the right
    step_owner: torch.Tensor  # [N] index of the problem each step belongs to
    step_index: torch.Tensor  # [N] 0-based position of the step within its problem
    n_steps: torch.Tensor  # [B]
    answer: torch.Tensor  # [B, La] answer characters followed by EOS, PAD on the right
    problems: list[Problem]

    def to(self, device) -> Batch:
        kw = {k: getattr(self, k).to(device) for k in ("x", "steps", "step_owner", "step_index", "n_steps", "answer")}
        return Batch(**kw, problems=self.problems)


def _pad(seqs: list[list[int]]) -> torch.Tensor:
    L = max(len(s) for s in seqs)
    out = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate(problems: list[Problem]) -> Batch:
    steps, owner, index = [], [], []
    for b, p in enumerate(problems):
        for t, s in enumerate(p.steps):
            steps.append(encode(s))
            owner.append(b)
            index.append(t)
    return Batch(
        x=_pad([encode(p.problem) for p in problems]),
        steps=_pad(steps),
        step_owner=torch.tensor(owner),
        step_index=torch.tensor(index),
        n_steps=torch.tensor([len(p.steps) for p in problems]),
        answer=_pad([encode(p.answer) + [EOS] for p in problems]),
        problems=problems,
    )


def written_text(p: Problem) -> tuple[list[int], int]:
    """Sequence for the written-reasoning control: problem, SEP, steps separated by SEP, ANS,
    answer, EOS. Returns the ids and the index where the model's own output starts."""
    ids = encode(p.problem) + [SEP]
    start = len(ids)
    for s in p.steps:
        ids += encode(s) + [SEP]
    ids += [ANS] + encode(p.answer) + [EOS]
    return ids, start
