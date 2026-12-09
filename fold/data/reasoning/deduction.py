"""Logical deduction in the style of ProntoQA (plan section 7.2).

A problem is a small ontology of made-up categories, one fact about a named entity and a
true/false query:

    Every wumpus is a yumpus. Yumpuses are not hot. Each dalpus is hot. ... Rex is a
    wumpus. True or false: Rex is hot.

Steps are single-hop inferences, each applying one rule to what is already known:

    Rex is a yumpus.
    Rex is not hot.

Depth (hops) is the number of steps: depth - 1 subtype rules along a chain of categories,
then one property rule on the last category of the chain.

Distractors, all chosen so the proof stays unique and the ontology consistent:
- an unreachable category that has the opposite value of the queried property (the
  classic ProntoQA distractor), sometimes with a further unreachable subtype;
- properties with other adjectives on chain categories;
- branches from chain categories to fresh categories, sometimes with a property.
Each adjective other than the queried one appears in at most one rule.

Name pools: made-up category words ("-us" words) and entity names are each split once,
independently of the data seed, into disjoint training and test pools. Adjectives are a
small closed vocabulary shared by all splits.

Answers: problem i of a split is True when i is even, so answers are balanced exactly.
"""

from __future__ import annotations

import re
from itertools import product
from random import Random

from fold.data.reasoning.common import Problem, problem_rng, split_pool

TASK = "deduction"
ORDERS: tuple[str, ...] = ("fixed",)
DEPTHS: dict[str, tuple[int, int]] = {
    "train": (1, 3),
    "test_id": (1, 3),
    "test_ood1": (4, 5),
    "test_ood2": (6, 8),
}

_ONSETS = ["b", "d", "f", "g", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "y", "z",
           "br", "dr", "gr", "sh", "st", "tr", "ch"]
_VOWELS = ["a", "e", "i", "o", "u"]
_CODAS = ["mp", "rp", "mb", "lp", "nt", "rk", "sk", "lt", "rv", "ng"]
_REAL_WORDS = {"rumpus", "tempus", "campus"}
WORDS = sorted({o + v + c + "us" for o, v, c in product(_ONSETS, _VOWELS, _CODAS)} - _REAL_WORDS)

NAMES = [
    "Alex", "Sam", "Max", "Rex", "Fae", "Wren", "Polly", "Stella", "Sally", "Jack", "Leo",
    "Nina", "Owen", "Ivy", "Hugo", "Iris", "Theo", "Ruby", "Finn", "Cora", "Milo", "Luna",
    "Otto", "Vera", "Abel", "Dora", "Ezra", "Gwen", "Hank", "Jude", "Kira", "Lars", "Mara",
    "Nell", "Oren", "Pia", "Quin", "Rosa", "Seth", "Tess", "Uma", "Vito", "Wade", "Yara",
    "Zane", "Bea", "Cyd", "Dex",
]

ADJECTIVES = [
    "hot", "red", "blue", "small", "happy", "bright", "wooden", "metallic", "shy", "kind",
    "fast", "sour", "sweet", "liquid", "opaque", "luminous", "feisty", "angry", "floral",
    "fruity", "earthy", "spicy", "bitter", "nervous", "mean", "rainy", "windy", "amenable",
]

TRAIN_WORDS, TEST_WORDS = split_pool(WORDS, 0.25, "deduction-words")
TRAIN_ENTITIES, TEST_ENTITIES = split_pool(NAMES, 0.25, "deduction-entities")

_SUBTYPE_TEMPLATES = ["Every {x} is a {y}.", "Each {x} is a {y}.", "{X}es are {y}es."]
_PROPERTY_TEMPLATES = ["Every {x} is {neg}{a}.", "Each {x} is {neg}{a}.", "{X}es are {neg}{a}."]
_CAT_STEP_RE = re.compile(r"^\s*(\w+) is an? (\w+)\.?\s*$")
_PROP_STEP_RE = re.compile(r"^\s*(\w+) is (not )?(\w+)\.?\s*$")


def _pools(split: str) -> tuple[list[str], list[str]]:
    return (TRAIN_WORDS, TRAIN_ENTITIES) if split == "train" else (TEST_WORDS, TEST_ENTITIES)


def _render(rng: Random, rule: dict) -> str:
    """Text of one rule: {"src", "dst"} is a subtype rule, {"src", "adj", "neg"} a property."""
    x = rule["src"]
    if "dst" in rule:
        return rng.choice(_SUBTYPE_TEMPLATES).format(x=x, X=x.capitalize(), y=rule["dst"])
    neg = "not " if rule["neg"] else ""
    return rng.choice(_PROPERTY_TEMPLATES).format(x=x, X=x.capitalize(), a=rule["adj"], neg=neg)


def _fact(entity: str, neg: bool, adj: str) -> str:
    return f"{entity} is {'not ' if neg else ''}{adj}."


def make_problem(rng: Random, depth: int, split: str, answer: bool) -> Problem:
    words, entities = _pools(split)
    entity = rng.choice(entities)
    n_branch = rng.randint(1, 3)  # distractor rules attached to the chain
    cats = rng.sample(words, depth + 2 + n_branch)
    chain, fresh = cats[:depth], cats[depth:]
    adjs = rng.sample(ADJECTIVES, 1 + n_branch)
    adj, other_adjs = adjs[0], adjs[1:]

    query_neg = rng.random() < 0.5
    neg = query_neg if answer else not query_neg  # polarity derivable from the ontology

    rules: list[dict] = [{"src": chain[i], "dst": chain[i + 1]} for i in range(depth - 1)]
    rules.append({"src": chain[-1], "adj": adj, "neg": neg})

    # Unreachable category with the opposite property, and maybe a subtype of it.
    d0 = fresh.pop()
    rules.append({"src": d0, "adj": adj, "neg": not neg})
    d1 = fresh.pop()
    if rng.random() < 0.5:
        rules.append({"src": d1, "dst": d0})

    # Distractors reachable from the chain; they never mention `adj` and never lead back
    # into the chain, so the proof stays unique.
    for b_adj in other_adjs:
        src = rng.choice(chain)
        if rng.random() < 0.5:
            rules.append({"src": src, "adj": b_adj, "neg": rng.random() < 0.5})
        else:
            e = fresh.pop()
            rules.append({"src": src, "dst": e})
            if rng.random() < 0.5:
                rules.append({"src": e, "adj": b_adj, "neg": rng.random() < 0.5})

    texts = [_render(rng, r) for r in rules]
    rng.shuffle(texts)
    query = _fact(entity, query_neg, adj)
    text = " ".join(texts) + f" {entity} is a {chain[0]}. True or false: {query}"

    steps = [f"{entity} is a {c}." for c in chain[1:]] + [_fact(entity, neg, adj)]
    return Problem(
        task=TASK,
        problem=text,
        steps=steps,
        answer="True" if answer else "False",
        depth=depth,
        order="fixed",
        meta={
            "split": split,
            "entity": entity,
            "start": chain[0],
            "chain": chain,
            "adj": adj,
            "query_neg": query_neg,
            "rules": rules,
        },
    )


def generate(n: int, split: str, seed: int, order: str = "fixed") -> list[Problem]:
    """`n` problems for `split`, depths uniform over the split's range, answers alternating."""
    if order != "fixed":
        raise ValueError("deduction has a single order, 'fixed'")
    lo, hi = DEPTHS[split]
    out = []
    for i in range(n):
        rng = problem_rng(seed, TASK, split, i)
        out.append(make_problem(rng, rng.randint(lo, hi), split, answer=i % 2 == 0))
    return out


def check_steps(problem: Problem, steps: list[str], allow_detours: bool = False) -> bool:
    """True if `steps` is a sound chain of single-hop inferences that decides the query.

    Each step must follow from the entity fact and earlier steps by one rule, and the last
    step must state the queried property (with the polarity the ontology implies). With
    `allow_detours=False` (default) the chain must also be minimal, i.e. exactly `depth`
    steps; because the proof is unique this means it equals the reference chain.
    """
    m = problem.meta
    entity = m["entity"]
    subtypes = {(r["src"], r["dst"]) for r in m["rules"] if "dst" in r}
    props = {(r["src"], r["adj"], r["neg"]) for r in m["rules"] if "adj" in r}
    cats = {m["start"]}
    last: tuple[str, bool] | None = None
    for s in steps:
        if (mc := _CAT_STEP_RE.match(s)) is not None:
            who, cat = mc.groups()
            if who != entity or not any((c, cat) in subtypes for c in cats):
                return False
            cats.add(cat)
            last = None
        elif (mp := _PROP_STEP_RE.match(s)) is not None:
            who, neg_s, a = mp.groups()
            neg = neg_s is not None
            if who != entity or not any((c, a, neg) in props for c in cats):
                return False
            last = (a, neg)
        else:
            return False
    if last is None or last[0] != m["adj"]:
        return False
    return allow_detours or len(steps) == problem.depth


def check_answer(problem: Problem, answer: str) -> bool:
    return answer.strip().lower() == problem.answer.lower()


def solve(problem: Problem) -> str:
    """Answer the query by forward chaining over the structured rules (used in tests)."""
    m = problem.meta
    cats, frontier = {m["start"]}, [m["start"]]
    while frontier:
        c = frontier.pop()
        for r in m["rules"]:
            if "dst" in r and r["src"] == c and r["dst"] not in cats:
                cats.add(r["dst"])
                frontier.append(r["dst"])
    negs = {r["neg"] for r in m["rules"] if "adj" in r and r["adj"] == m["adj"] and r["src"] in cats}
    assert len(negs) == 1, "query must be decided by exactly one reachable polarity"
    return "True" if negs.pop() == m["query_neg"] else "False"
