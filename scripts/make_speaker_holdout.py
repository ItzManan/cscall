"""Build a speaker- AND sentence-disjoint split from the HiACC manifests.

HiACC's official split shares all 24 speakers between train and test, and ~29% of
test sentences also appear (exactly or near-exactly) in train. This script holds out
N speakers entirely: every clip of theirs (from train/val/test) becomes the eval set,
and any training clip whose sentence matches an eval sentence (exact or >=0.9 char
similarity) is dropped, so the eval set is new voices AND new sentences.

Usage: python scripts/make_speaker_holdout.py [--n-speakers 4] [--seed 0] [--out-dir data/manifests/holdout]
Writes train.jsonl, val.jsonl (early stopping), eval.jsonl, split_info.json.
"""
import argparse
import difflib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")


def text_key(t: str) -> str:
    t = unicodedata.normalize("NFC", t.lower())
    t = "".join(c for c in t if not unicodedata.category(c).startswith("P"))
    return " ".join(t.split())


def similar(a: str, b: str, thr: float = 0.9) -> bool:
    m = difflib.SequenceMatcher(None, a, b)
    return m.quick_ratio() >= thr and m.ratio() >= thr


def build(manifest_dir: Path, n_speakers: int, seed: int) -> tuple[list[dict], list[dict], list[dict], dict]:
    rows = {s: [json.loads(l) for l in (manifest_dir / f"codeswitch_{s}.jsonl").open(encoding="utf-8")] for s in SPLITS}
    speakers = sorted({r["speaker"] for s in SPLITS for r in rows[s]})
    held = sorted(random.Random(seed).sample(speakers, n_speakers))

    eval_rows = [r for s in SPLITS for r in rows[s] if r["speaker"] in held]
    eval_keys = {text_key(r["text"]) for r in eval_rows}
    train_cands = [r for r in rows["train"] if r["speaker"] not in held]

    train_rows, dropped = [], 0
    for r in train_cands:
        k = text_key(r["text"])
        if k in eval_keys or any(similar(k, e) for e in eval_keys):
            dropped += 1
        else:
            train_rows.append(r)

    # Validation for early stopping: kept speakers' original val clips, minus any whose
    # sentence is in train (would flatter val loss) or in eval (would leak eval text).
    train_keys = {text_key(r["text"]) for r in train_rows}
    val_rows = []
    for r in rows["val"]:
        if r["speaker"] in held:
            continue
        k = text_key(r["text"])
        if k in train_keys or k in eval_keys or any(similar(k, e) for e in eval_keys | train_keys):
            continue
        val_rows.append(r)

    info = {
        "seed": seed,
        "held_out_speakers": held,
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "n_val": len(val_rows),
        "train_dropped_for_sentence_overlap": dropped,
        "original_train": len(rows["train"]),
        "eval_cs_buckets": dict(Counter(r["cs_bucket"] for r in eval_rows)),
        "train_cs_buckets": dict(Counter(r["cs_bucket"] for r in train_rows)),
        "eval_from_split": dict(Counter(s for s in SPLITS for r in rows[s] if r["speaker"] in held)),
    }
    return train_rows, val_rows, eval_rows, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-dir", default="data/manifests")
    ap.add_argument("--out-dir", default="data/manifests/holdout")
    ap.add_argument("--n-speakers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train_rows, val_rows, eval_rows, info = build(Path(a.manifest_dir), a.n_speakers, a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in (("train", train_rows), ("val", val_rows), ("eval", eval_rows)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "split_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
