"""Phase B1 analysis on the speaker- and sentence-held-out split (555 clips, 4 unseen speakers).

Compares every model against the Phase A held-out model ("holdout", WER 0.251), with
95% CIs from a paired clip bootstrap and a (coarse, 4-speaker) speaker bootstrap.

Inputs (all decoded with the same eval manifest, GPU fp16, language=None):
  results/phaseA/holdout_run/hyps_{base,holdout}.jsonl
  results/phaseB/b1_run/out/hyps_{turbo,es,wide_es,wide_es_specaug}.jsonl
  results/phaseB/b1_run/out/train_history_*.json

Usage: uv run python results/phaseB/analyze.py   -> writes results/phaseB/b1_report.md
"""
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

from cscall.normalize import normalize_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("phaseA_analyze", ROOT / "results/phaseA/analyze.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SOURCES = {
    "base": ROOT / "results/phaseA/holdout_run/hyps_base.jsonl",
    "turbo": HERE / "b1_run/out/hyps_turbo.jsonl",
    "holdout": ROOT / "results/phaseA/holdout_run/hyps_holdout.jsonl",
    "es": HERE / "b1_run/out/hyps_es.jsonl",
    "wide_es": HERE / "b1_run/out/hyps_wide_es.jsonl",
    "wide_es_specaug": HERE / "b1_run/out/hyps_wide_es_specaug.jsonl",
}
DESCR = {
    "base": "whisper-small, zero-shot",
    "turbo": "whisper-large-v3-turbo, zero-shot",
    "holdout": "Phase A LoRA (q,v; r=32; lr 1e-3; 3 epochs; last checkpoint)",
    "es": "same LoRA, up to 6 epochs, best checkpoint by val loss",
    "wide_es": "LoRA on q,k,v,out,fc1,fc2; lr 5e-4; best by val loss",
    "wide_es_specaug": "wide_es + SpecAugment",
}
REF = "holdout"
N_BOOT = 1000


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def ci(xs: list[float]) -> tuple[float, float]:
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def clip_bootstrap(clips: dict[str, dict], ids: list[str]):
    """Paired clip resampling: CI per model and CI of (REF - model)."""
    rng = random.Random(0)
    names = list(clips)
    samples = {m: [] for m in names}
    deltas = {m: [] for m in names}
    for _ in range(N_BOOT):
        pick = rng.choices(ids, k=len(ids))
        ws = {m: A.wer_of(clips[m], pick) for m in names}
        for m in names:
            samples[m].append(ws[m])
            deltas[m].append(ws[REF] - ws[m])
    return {m: ci(samples[m]) for m in names}, {m: ci(deltas[m]) for m in names}


def main() -> None:
    rows = {m: load(p) for m, p in SOURCES.items()}
    ids = [r["id"] for r in rows["base"]]
    for m, rs in rows.items():
        assert sorted(r["id"] for r in rs) == sorted(ids), f"{m}: different clips"
    spk = {r["id"]: r["speaker"] for r in rows["base"]}
    bucket = {r["id"]: r["cs_bucket"] for r in rows["base"]}
    names = list(SOURCES)

    out = [f"# Phase B1: held-out speakers and sentences ({len(ids)} clips, speakers "
           f"{', '.join(sorted(set(spk.values())))})\n",
           f"Deltas are `{REF} − model` (positive = model better than the Phase A LoRA). "
           f"95% CIs: paired clip bootstrap; [spk] = speaker bootstrap over only 4 speakers (coarse).\n",
           "\n## Models\n", "| name | what |", "|---|---|"]
    out += [f"| {m} | {DESCR[m]} |" for m in names]

    out += ["\n## Training (val = kept speakers' val clips, disjoint in sentence from train and eval)\n",
            "| run | val loss by epoch | best epoch | epochs run | train time |", "|---|---|---|---|---|"]
    for m in ("es", "wide_es", "wide_es_specaug"):
        h = json.loads((HERE / f"b1_run/out/train_history_{m}.json").read_text(encoding="utf-8"))
        losses = [(round(r["epoch"]), r["eval_loss"]) for r in h["log_history"] if "eval_loss" in r]
        best = min(losses, key=lambda x: x[1])
        rt = next(r["train_runtime"] for r in h["log_history"] if "train_runtime" in r)
        out.append(f"| {m} | " + ", ".join(f"{l:.3f}" for _, l in losses) +
                   f" | {best[0]} ({best[1]:.3f}) | {h['epochs_run']:.0f} | {rt / 60:.0f} min |")

    subsets = {"all": ids}
    for b in ("none", "low", "mid", "high"):
        subsets[f"cs={b}"] = [i for i in ids if bucket[i] == b]
    for s in sorted(set(spk.values())):
        subsets[f"speaker {s}"] = [i for i in ids if spk[i] == s]

    for metric, norm in (("strict", normalize_text), ("loose", A.loose)):
        clips = {m: A.per_clip(rows[m], norm) for m in names}
        out += [f"\n## {metric} WER\n",
                "| subset | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for sname, sids in subsets.items():
            cells = [f"{A.wer_of(clips[m], sids):.3f}" for m in names]
            out.append(f"| {sname} | {len(sids)} | " + " | ".join(cells) + " |")

        cis, dcis = clip_bootstrap(clips, ids)
        sp_cis, sp_d = A.speaker_bootstrap([clips[REF]] + [clips[m] for m in names], ids, spk)
        out += [f"\n{metric}, all clips, with CIs:\n",
                f"| model | WER [95% CI] | Δ vs {REF} [clip CI] | Δ [spk CI] |", "|---|---|---|---|"]
        for k, m in enumerate(names, start=1):
            w = A.wer_of(clips[m], ids)
            d = A.wer_of(clips[REF], ids) - w
            out.append(f"| {m} | {w:.3f} [{cis[m][0]:.3f}, {cis[m][1]:.3f}] | "
                       f"{d:+.3f} [{dcis[m][0]:+.3f}, {dcis[m][1]:+.3f}] | "
                       f"[{sp_d[k][0]:+.3f}, {sp_d[k][1]:+.3f}] |")

    keys = ["devanagari", "latin", "devanagari+latin", "urdu/arabic", "urdu/arabic+latin", "empty/other"]
    out += ["\n## Output script\n", "| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for m in ["reference"] + names:
        src = rows["base"] if m == "reference" else rows[m]
        c = Counter(A.script_of(r["ref"] if m == "reference" else r["hyp"]) for r in src)
        out.append(f"| {m} | " + " | ".join(str(c.get(k, 0)) for k in keys) + " |")

    report = "\n".join(out) + "\n"
    (HERE / "b1_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
