"""Text data: tokenizer training and token shards.

Shards are flat uint16 arrays of token ids, with an end-of-document token between documents.

    python -m fold.data.text tinystories --out data/tinystories --vocab 4096
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOS = "<|eos|>"
TINYSTORIES_VALID = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"


def train_tokenizer(docs: Iterable[str], vocab: int, out: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(docs, trainer=trainer)
    tok.save(str(out))
    return tok


def write_shard(docs: Iterable[str], tok: Tokenizer, out: Path, batch: int = 1024) -> int:
    """Tokenize documents into a uint16 shard. Returns the number of tokens written."""
    assert tok.get_vocab_size() <= 65536
    eos = tok.token_to_id(EOS)
    n = 0
    with open(out, "wb") as f:
        buf: list[str] = []

        def flush() -> None:
            nonlocal n
            for enc in tok.encode_batch(buf):
                arr = np.asarray(enc.ids + [eos], dtype=np.uint16)
                f.write(arr.tobytes())
                n += len(arr)
            buf.clear()

        for d in docs:
            buf.append(d)
            if len(buf) == batch:
                flush()
        if buf:
            flush()
    return n


def file_digest(path: Path, limit: int = 1 << 24) -> str:
    """SHA-256 of the file size and its first 16 MB: cheap identity for run records."""
    h = hashlib.sha256(str(path.stat().st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(limit))
    return h.hexdigest()[:16]


def tinystories_docs(path: Path) -> Iterator[str]:
    text = path.read_text(encoding="utf-8")
    for d in text.split("<|endoftext|>"):
        d = d.strip()
        if d:
            yield d


def prepare_tinystories(out: Path, vocab: int, val_frac: float = 0.05) -> dict:
    """Smoke-test corpus: the TinyStories validation file (about 20 MB), split by document."""
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "TinyStories-valid.txt"
    if not raw.exists():
        urllib.request.urlretrieve(TINYSTORIES_VALID, raw)
    docs = list(tinystories_docs(raw))
    # Split by a hash of the document so the split does not depend on order.
    is_val = [int(hashlib.sha1(d.encode()).hexdigest(), 16) % 1000 < val_frac * 1000 for d in docs]
    train = [d for d, v in zip(docs, is_val) if not v]
    val = [d for d, v in zip(docs, is_val) if v]
    tok = train_tokenizer(train, vocab, out / "tokenizer.json")
    info = {
        "source": TINYSTORIES_VALID,
        "license": "CDLA-Sharing-1.0",
        "vocab": tok.get_vocab_size(),
        "train_docs": len(train),
        "val_docs": len(val),
        "train_tokens": write_shard(train, tok, out / "train.bin"),
        "val_tokens": write_shard(val, tok, out / "val.bin"),
    }
    info["train_digest"] = file_digest(out / "train.bin")
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=["tinystories"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=int, default=4096)
    args = ap.parse_args()
    print(json.dumps(prepare_tinystories(args.out, args.vocab), indent=2))


if __name__ == "__main__":
    main()
