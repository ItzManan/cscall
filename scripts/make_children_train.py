"""Add HiACC's children corpus (20 more speakers) to the speaker-held-out training set.

A child clip is dropped if it shares any 5-gram with an eval or val clip, or if it is short
enough to be contained whole in one: speakers of both corpora read the same stories, and the
point of the eval set is unseen text. (Stricter than the original split; see strict_eval_ids.py.)

Usage: python scripts/make_children_train.py   -> data/manifests/holdout/train_children.jsonl
"""
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from strict_eval_ids import read, ngrams  # noqa: E402

from cscall.normalize import normalize_text  # noqa: E402

M = ROOT / "data/manifests/holdout"


def drop_overlapping(rows: list[dict], held_rows: list[dict], n: int = 5) -> list[dict]:
    held = set()
    for r in held_rows:
        w = normalize_text(r["text"]).split()
        for k in range(1, n + 1):
            held.update(tuple(w[i:i + k]) for i in range(len(w) - k + 1))
    return [r for r in rows if ngrams(r["text"], n) and not ngrams(r["text"], n) & held]


def main() -> None:
    spec = importlib.util.spec_from_file_location("b", ROOT / "data/build_hiacc_manifests.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    child = [asdict(u) for s in b.SPLITS for u in b.build_split_rows("data/raw/hiacc/Corpus/children", s)
             if Path(u.audio_path).exists()]
    kept = drop_overlapping(child, read(M / "eval.jsonl") + read(M / "val.jsonl"))
    rows = read(M / "train.jsonl") + kept
    with (M / "train_children.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"children: {len(child)} clips, kept {len(kept)}; combined train {len(rows)}")


if __name__ == "__main__":
    main()
