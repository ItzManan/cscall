"""Find earlier training/eval artifacts that can be reused instead of recomputed.

Cloud jobs (Kaggle) attach earlier outputs read-only under some input root. Every
artifact carries a fingerprint of what produced it, and is reused only on an exact
match, so a model trained on a different split or recipe is never picked up by mistake.

  <model_dir>/train_fingerprint.json   {"fingerprint": ..., "recipe": {...}}
  <model_dir>/ct2/model.bin            finished, exported model
  <model_dir>/train/checkpoint-<step>/ resumable trainer checkpoints
  hyps_<name>.jsonl + hyps_<name>.meta.json {"fingerprint": ..., "n_clips": ...}
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Optional

TRAIN_FP_FILE = "train_fingerprint.json"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(payload: dict) -> str:
    """Stable short hash of a JSON-serialisable description of a step."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def train_fingerprint(train_manifest: str | Path, recipe: dict) -> str:
    return fingerprint({"train_manifest_sha256": file_sha256(train_manifest), "recipe": recipe})


def eval_fingerprint(eval_manifest: str | Path, model_id: str, decode: dict) -> str:
    """model_id: a hub name like "small", or "trained:<train fingerprint>"."""
    return fingerprint(
        {"eval_manifest_sha256": file_sha256(eval_manifest), "model": model_id, "decode": decode}
    )


def write_train_fingerprint(model_dir: str | Path, fp: str, recipe: dict) -> None:
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    (Path(model_dir) / TRAIN_FP_FILE).write_text(
        json.dumps({"fingerprint": fp, "recipe": recipe}, indent=2) + "\n", encoding="utf-8"
    )


def _walk(roots: Iterable[str | Path], filename: str):
    for root in roots:
        for dirpath, _dirs, files in os.walk(root, followlinks=False):
            if filename in files:
                yield Path(dirpath) / filename


def _model_dirs(roots, fp: str):
    for f in _walk(roots, TRAIN_FP_FILE):
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("fingerprint") == fp:
                yield f.parent
        except (ValueError, OSError):
            continue


def find_trained_model(roots: Iterable[str | Path], fp: str) -> Optional[Path]:
    """A finished CT2 export whose training fingerprint matches, else None."""
    for d in _model_dirs(roots, fp):
        if (d / "ct2" / "model.bin").is_file():
            return d / "ct2"
    return None


def find_merged_model(roots: Iterable[str | Path], fp: str) -> Optional[Path]:
    """A merged HF model whose training fingerprint matches: training finished but the
    CT2 export did not (B2: the converter failed after hours of training)."""
    for d in _model_dirs(roots, fp):
        m = d / "merged"
        if (m / "config.json").is_file() and (
            any(m.glob("*.safetensors")) or (m / "pytorch_model.bin").is_file()
        ):
            return m
    return None


def find_latest_checkpoint(roots: Iterable[str | Path], fp: str) -> Optional[Path]:
    """Highest-step trainer checkpoint under a matching model dir, else None."""
    best: tuple[int, Optional[Path]] = (-1, None)
    for d in _model_dirs(roots, fp):
        for ck in (d / "train").glob("checkpoint-*"):
            try:
                step = int(ck.name.split("-", 1)[1])
            except ValueError:
                continue
            if (ck / "trainer_state.json").is_file() and step > best[0]:
                best = (step, ck)
    return best[1]


def write_hyps_meta(hyps_path: str | Path, fp: str, n_clips: int) -> None:
    Path(str(hyps_path).removesuffix(".jsonl") + ".meta.json").write_text(
        json.dumps({"fingerprint": fp, "n_clips": n_clips}) + "\n", encoding="utf-8"
    )


def find_hyps(roots: Iterable[str | Path], name: str, fp: str) -> tuple[Optional[Path], bool]:
    """(path, complete) of the most complete matching hyps_<name>.jsonl, or (None, False)."""
    best: tuple[int, Optional[Path], bool] = (-1, None, False)
    for meta in _walk(roots, f"hyps_{name}.meta.json"):
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        hyps = meta.with_name(f"hyps_{name}.jsonl")
        if m.get("fingerprint") != fp or not hyps.is_file():
            continue
        with open(hyps, encoding="utf-8") as fh:
            n = sum(1 for line in fh if line.strip())
        if n > best[0]:
            best = (n, hyps, n >= int(m.get("n_clips", 1 << 30)))
    return best[1], best[2]
