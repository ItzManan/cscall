"""List eval clips that share no word n-gram with any training clip.

make_speaker_holdout.py removes exact and near-duplicate sentences, but HiACC speakers read
the same stories, so a train clip can still contain a phrase of an eval clip. WER on the
clips listed here is free of that overlap.

Usage: python scripts/strict_eval_ids.py --eval E.jsonl --train T.jsonl [T2.jsonl ...] --out ids.json
"""
import argparse
import json
from pathlib import Path

from cscall.normalize import normalize_text


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """Word n-grams; a text shorter than n words counts as one n-gram of its own length."""
    w = normalize_text(text).split()
    if not w:
        return set()
    if len(w) < n:
        return {tuple(w)}
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def contains_any(text: str, grams: set[tuple[str, ...]], n: int) -> bool:
    """True if text contains one of grams (which may be shorter than n)."""
    w = normalize_text(text).split()
    return any(tuple(w[i:i + k]) in grams for k in range(1, n + 1) for i in range(len(w) - k + 1))


def strict_ids(eval_rows: list[dict], train_rows: list[dict], n: int = 5) -> list[str]:
    train_grams = set()
    for r in train_rows:
        w = normalize_text(r["text"]).split()
        for k in range(1, n + 1):
            train_grams.update(tuple(w[i:i + k]) for i in range(len(w) - k + 1))
    return [r["id"] for r in eval_rows if ngrams(r["text"], n) and not ngrams(r["text"], n) & train_grams]


def read(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = read(a.eval)
    ids = strict_ids(ev, [r for t in a.train for r in read(t)], a.n)
    Path(a.out).write_text(json.dumps(ids, indent=0) + "\n", encoding="utf-8")
    print(f"{len(ids)} of {len(ev)} eval clips share no {a.n}-gram with train")


if __name__ == "__main__":
    main()
