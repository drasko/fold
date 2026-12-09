"""Arithmetic dependency graphs (plan section 7.2).

A problem defines variables through binary operations over constants and other
variables, lists the definitions in shuffled order and asks for one target variable:

    Mod 100. qe = 41 + rd; rd = 17 * 9; tu = qe - 63; ... Find tu.

Design choices:

- Value range: all arithmetic is modulo 100, so every value is an integer in 0..99 and
  stays a short token. Operations are +, - and * (written with ASCII symbols), applied
  as written and then reduced mod 100; subtraction wraps (5 - 7 = 98).
- Every definition is a binary operation, so each needed variable costs exactly one
  written step, e.g. "rd = 17 * 9 = 53". Depth is the number of variables the target
  depends on, the target included. Some distractor definitions (1 to 3) are not
  needed; they may use needed variables but the target never depends on them.
- Name pools: variables are two-letter lowercase names. The 676 names are split once,
  independently of the data seed, into a training pool (75%) and a disjoint test pool.
- Constant pools: literal constants are 2..99, also split into disjoint training and test
  pools. Intermediate values are mod 100 and therefore necessarily overlap between
  training and test; only the literals written in the problem text are disjoint.
- Orders. Fixed: topological order with ties broken by variable name, so exactly one
  step sequence is correct. Free: a uniformly random topological order (sampled with
  exact counts of linear extensions). For depth >= 3 every graph has at least two
  leaf variables, so at least the first position has several valid next steps.
- Free-order validity: meta["valid_next"][i] lists, as step strings, every step that may
  validly come at position i given the reference steps before it (for fixed order it
  is just the canonical step). meta["n_orders"] is the number of valid step orders.
  `check_steps` re-derives validity from the graph, so it accepts any valid order.
"""

from __future__ import annotations

import heapq
import re
import string
from itertools import product
from random import Random

from fold.data.reasoning.common import Problem, problem_rng, split_pool

TASK = "arithmetic"
ORDERS: tuple[str, ...] = ("fixed", "free")
MODULUS = 100
DEPTHS: dict[str, tuple[int, int]] = {
    "train": (2, 6),
    "test_id": (2, 6),
    "test_ood1": (7, 9),
    "test_ood2": (10, 14),
}

TRAIN_NAMES, TEST_NAMES = split_pool(
    ["".join(t) for t in product(string.ascii_lowercase, repeat=2)], 0.25, "arith-names"
)
TRAIN_CONSTS, TEST_CONSTS = (
    [int(c) for c in pool]
    for pool in split_pool([str(c) for c in range(2, MODULUS)], 0.25, "arith-consts")
)

_OPS = ("+", "-", "*")
_STEP_RE = re.compile(r"^\s*([a-z]+)\s*=\s*([a-z]+|\d+)\s*([+\-*])\s*([a-z]+|\d+)\s*=\s*(\d+)\s*$")


def _apply(a: int, op: str, b: int) -> int:
    if op == "+":
        return (a + b) % MODULUS
    if op == "-":
        return (a - b) % MODULUS
    return (a * b) % MODULUS


def _pools(split: str) -> tuple[list[str], list[int]]:
    return (TRAIN_NAMES, TRAIN_CONSTS) if split == "train" else (TEST_NAMES, TEST_CONSTS)


def _needed_graph(rng: Random, depth: int) -> list[list[int | None]]:
    """Operand structure of the needed variables, in generation order.

    Returns for each variable i a list of two slots, each an earlier variable index or
    None (a constant). The last variable is the target, and every other variable is an
    ancestor of it. Bookkeeping: `unused` holds variables no later variable has used yet;
    each new variable consumes k of them and adds itself. To end with only the target
    unused, |unused| after variable i may not exceed the number of variables left.
    """
    while True:
        slots: list[list[int | None]] = []
        unused: list[int] = []
        for i in range(depth):
            left = depth - i
            ks = [k for k in (0, 1, 2) if k <= len(unused) and len(unused) - k + 1 <= left]
            if i > 0 and 0 in ks and len(ks) > 1 and rng.random() < 0.5:
                ks.remove(0)  # bias towards connected graphs; leaves still appear often
            k = rng.choice(ks)
            chosen = rng.sample(unused, k)
            for v in chosen:
                unused.remove(v)
            ops: list[int | None] = list(chosen)
            used = [j for j in range(i) if j not in unused and j not in chosen]
            while len(ops) < 2:
                # Second operand: an already-used variable sometimes (not for leaves).
                if k > 0 and used and rng.random() < 0.3:
                    v = rng.choice(used)
                    used.remove(v)
                    ops.append(v)
                else:
                    ops.append(None)
            if k == 0 and i > 0 and used and rng.random() < 0.3:
                ops[0] = rng.choice(used)  # non-leaf that only reuses a consumed variable
            rng.shuffle(ops)
            slots.append(ops)
            unused.append(i)
        n_leaves = sum(all(o is None for o in s) for s in slots)
        if depth < 3 or n_leaves >= 2:
            return slots


def _canonical_order(names: list[str], preds: list[set[int]]) -> list[int]:
    """Topological order, ties broken by variable name."""
    indeg = [len(p) for p in preds]
    succ: list[list[int]] = [[] for _ in names]
    for v, ps in enumerate(preds):
        for u in ps:
            succ[u].append(v)
    heap = [(names[v], v) for v in range(len(names)) if indeg[v] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        _, v = heapq.heappop(heap)
        out.append(v)
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, (names[w], w))
    return out


def _count_orders(preds: list[set[int]]) -> tuple[dict[int, int], list[int]]:
    """Number of topological orders completing each reachable set of done variables."""
    n = len(preds)
    pmask = [sum(1 << u for u in ps) for ps in preds]
    full = (1 << n) - 1
    memo: dict[int, int] = {full: 1}

    def count(mask: int) -> int:
        if mask in memo:
            return memo[mask]
        total = sum(
            count(mask | (1 << v))
            for v in range(n)
            if not mask >> v & 1 and pmask[v] & mask == pmask[v]
        )
        memo[mask] = total
        return total

    count(0)
    return memo, pmask


def _uniform_order(rng: Random, preds: list[set[int]]) -> tuple[list[int], int]:
    """A topological order drawn uniformly from all of them, and how many there are."""
    memo, pmask = _count_orders(preds)
    n, mask, out = len(preds), 0, []
    for _ in range(n):
        avail = [v for v in range(n) if not mask >> v & 1 and pmask[v] & mask == pmask[v]]
        weights = [memo[mask | (1 << v)] for v in avail]
        v = rng.choices(avail, weights=weights)[0]
        out.append(v)
        mask |= 1 << v
    return out, memo[0]


def make_problem(rng: Random, depth: int, split: str, order: str) -> Problem:
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    name_pool, const_pool = _pools(split)
    n_distract = rng.randint(1, 3)
    names = rng.sample(name_pool, depth + n_distract)
    slots = _needed_graph(rng, depth)

    # Distractors: operands are constants, needed variables or earlier distractors.
    for i in range(depth, depth + n_distract):
        slots.append([rng.randrange(i) if rng.random() < 0.5 else None for _ in range(2)])

    defs: dict[str, list[str]] = {}
    values: dict[str, int] = {}
    for i, (s0, s1) in enumerate(slots):
        op = rng.choice(_OPS)
        a = names[s0] if s0 is not None else str(rng.choice(const_pool))
        b = names[s1] if s1 is not None else str(rng.choice(const_pool))
        defs[names[i]] = [a, op, b]
        values[names[i]] = _apply(_value(a, values), op, _value(b, values))

    target = names[depth - 1]
    # Shuffle the text before any order-dependent draw, so the fixed- and free-order
    # versions of a problem have identical text.
    lines = [f"{v} = {' '.join(defs[v])}" for v in defs]
    rng.shuffle(lines)
    text = f"Mod {MODULUS}. " + "; ".join(lines) + f". Find {target}."
    needed = names[:depth]
    preds = [{needed.index(o) for o in (defs[v][0], defs[v][2]) if o in values} for v in needed]

    if order == "fixed":
        idx_order = _canonical_order(needed, preds)
        n_orders = _count_orders(preds)[0][0]
    else:
        idx_order, n_orders = _uniform_order(rng, preds)
    seq = [needed[i] for i in idx_order]
    steps = [_step_text(v, defs, values) for v in seq]

    # Valid next steps after each reference prefix.
    valid_next: list[list[str]] = []
    done: set[str] = set()
    for v in seq:
        if order == "fixed":
            valid_next.append([_step_text(v, defs, values)])
        else:
            avail = sorted(
                w for w in needed if w not in done and all(o in done for o in _var_operands(w, defs))
            )
            valid_next.append([_step_text(w, defs, values) for w in avail])
        done.add(v)

    return Problem(
        task=TASK,
        problem=text,
        steps=steps,
        answer=str(values[target]),
        depth=depth,
        order=order,
        meta={
            "split": split,
            "modulus": MODULUS,
            "target": target,
            "defs": defs,
            "values": values,
            "needed": sorted(needed),
            "distractors": sorted(names[depth:]),
            "valid_next": valid_next,
            "n_orders": n_orders,
        },
    )


def _value(operand: str, values: dict[str, int]) -> int:
    return values[operand] if operand in values else int(operand)


def _var_operands(v: str, defs: dict[str, list[str]]) -> list[str]:
    return [o for o in (defs[v][0], defs[v][2]) if o in defs]


def _step_text(v: str, defs: dict[str, list[str]], values: dict[str, int]) -> str:
    a, op, b = defs[v]
    return f"{v} = {a} {op} {b} = {values[v]}"


def generate(n: int, split: str, order: str, seed: int) -> list[Problem]:
    """`n` problems for `split`, depths uniform over the split's range."""
    lo, hi = DEPTHS[split]
    out = []
    for i in range(n):
        rng = problem_rng(seed, TASK, split, i)
        out.append(make_problem(rng, rng.randint(lo, hi), split, order))
    return out


def check_steps(problem: Problem, steps: list[str], any_order: bool | None = None) -> bool:
    """True if `steps` compute exactly the needed variables, correctly, in a valid order.

    Each step must be "v = x op y = value", with the expression exactly as defined, every
    variable operand computed by an earlier step and the value correct. Unneeded
    (distractor) steps and repeated steps are rejected; since every needed variable is
    an ancestor of the target, the target is necessarily last. By default fixed-order
    problems require the canonical order and free-order problems accept any valid
    order; pass `any_order` to override.
    """
    if any_order is None:
        any_order = problem.order == "free"
    if not any_order:
        return [_normalise(s) for s in steps] == [_normalise(s) for s in problem.steps]
    defs: dict[str, list[str]] = problem.meta["defs"]
    values: dict[str, int] = problem.meta["values"]
    needed = set(problem.meta["needed"])
    done: set[str] = set()
    for s in steps:
        m = _STEP_RE.match(s)
        if m is None:
            return False
        v, a, op, b, val = m.groups()
        if v not in needed or v in done or [a, op, b] != defs[v]:
            return False
        if any(o in defs and o not in done for o in (a, b)):
            return False  # uses a variable before computing it
        if int(val) != values[v]:
            return False
        done.add(v)
    return done == needed


def check_answer(problem: Problem, answer: str) -> bool:
    return answer.strip() == problem.answer


def _normalise(step: str) -> str:
    return " ".join(step.split())
