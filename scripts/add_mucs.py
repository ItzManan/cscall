"""Append a sample of MUCS 2021 Hindi-English speech (OpenSLR 104, CC-BY-4.0) to a manifest.

Runs on the training machine: downloads a few parquet shards of the Hugging Face copy, keeps
clips whose transcript mixes both scripts, drops any that share a 5-gram with --exclude
manifests, and writes 16 kHz wavs plus <base rows> + <MUCS rows>. Deterministic for a seed.
"""
import argparse
import io
import json
import random
import re
from pathlib import Path

from make_children_train import drop_overlapping
from strict_eval_ids import read

REPO = "dianavdavidson/MUCS-Hinglish"
DEV, LAT = re.compile(r"[\u0900-\u097f]"), re.compile(r"[A-Za-z]{2,}")


def clean(text: str) -> str | None:
    """Usable transcript, or None (markup, digits spelled inconsistently, one script only)."""
    if "\\" in text or re.search(r"[<>{}\[\]_=/*#@|0-9०-९]", text):
        return None
    text = re.sub(r"\s+", " ", text.replace(";", " ")).strip()
    return text if DEV.search(text) and LAT.search(text) and len(text.split()) >= 4 else None


def main() -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--exclude", nargs="+", required=True)
    ap.add_argument("--shards", default="0,11,22")
    ap.add_argument("--max-clips", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    audio_dir = Path(a.audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    cands, blobs = [], {}
    for s in a.shards.split(","):
        p = hf_hub_download(REPO, f"data/train-{int(s):05d}-of-00023.parquet", repo_type="dataset")
        for r in pq.read_table(p, columns=["segment_id", "speaker_id", "transcript", "audio"]).to_pylist():
            t = clean(r["transcript"] or "")
            if t:
                cands.append({"id": f"MUCS_{r['segment_id']}", "speaker": f"MUCS_{r['speaker_id']}", "text": t})
                blobs[cands[-1]["id"]] = r["audio"]["bytes"]
    n_cand = len(cands)
    cands = drop_overlapping(cands, [r for e in a.exclude for r in read(e)])
    random.Random(a.seed).shuffle(cands)
    kept = []
    for c in cands:
        if len(kept) >= a.max_clips:
            break
        wav, sr = sf.read(io.BytesIO(blobs[c["id"]]), dtype="int16")
        if sr != 16000 or wav.ndim != 1 or not 1.5 <= len(wav) / sr <= 20:
            continue
        path = audio_dir / f"{c['id']}.wav"
        sf.write(path, wav, sr, subtype="PCM_16")
        kept.append({"id": c["id"], "audio_path": str(path), "text": c["text"], "speaker": c["speaker"],
                     "lang": "hi-en", "accent": None, "cs_density": 0.0, "cs_bucket": "none"})
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in read(a.base) + kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"MUCS: {n_cand} mixed-script clips, {len(cands)} without eval overlap, kept {len(kept)} "
          f"from {len({r['speaker'] for r in kept})} speakers")


if __name__ == "__main__":
    main()
