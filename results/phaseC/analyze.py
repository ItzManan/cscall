"""Phase C analysis: streaming vs offline on the held-out split (555 clips, 4 unseen speakers).

Streaming hyps replay each clip through the live pipeline (`cscall baseline --streaming`,
kernel itzmanan/cscall-phasec-stream); offline hyps are the B1 / Phase A runs with the same
model, eval manifest and decode settings (GPU fp16, language=None).

Usage: uv run python results/phaseC/analyze.py   -> writes results/phaseC/stream_report.md
"""
import importlib.util
import json
import random
from pathlib import Path

import jiwer
import numpy as np

from cscall.normalize import normalize_text
from cscall.streaming.evaluate import latency_summary

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("phaseA_analyze", ROOT / "results/phaseA/analyze.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

PAIRS = {  # model -> (offline hyps, streaming hyps)
    "whisper-small": (ROOT / "results/phaseA/holdout_run/hyps_base.jsonl", HERE / "stream_run/out/hyps_base_stream.jsonl"),
    "es (B1 LoRA)": (ROOT / "results/phaseB/b1_run/out/hyps_es.jsonl", HERE / "stream_run/out/hyps_es_stream.jsonl"),
    "es, pipeline v2": (ROOT / "results/phaseB/b1_run/out/hyps_es.jsonl", HERE / "stream_run2/out/hyps_es_stream.jsonl"),
    "es, v2 + tailcut": (ROOT / "results/phaseB/b1_run/out/hyps_es.jsonl", HERE / "halluc_run/out/hyps_es_stream_tailcut.jsonl"),
    "es, v2 + hst 2s": (ROOT / "results/phaseB/b1_run/out/hyps_es.jsonl", HERE / "halluc_run/out/hyps_es_stream_hst.jsonl"),
    "es, v2 + both": (ROOT / "results/phaseB/b1_run/out/hyps_es.jsonl", HERE / "halluc_run/out/hyps_es_stream_both.jsonl"),
    "es, pipeline v3 (aligned)": (ROOT / "results/phaseB/b1_run/out/hyps_es.jsonl", HERE / "align_run/out/hyps_es_stream.jsonl"),
    "turbo_wer (B2), pipeline v3": (ROOT / "results/phaseB/b2_run/out/hyps_turbo_wer.jsonl", HERE / "turbo_run/out/hyps_turbo_wer_stream.jsonl"),
}
N_BOOT = 1000


def load(p: Path) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(l) for l in p.open(encoding="utf-8") if l.strip())}


def ops(rows: list[dict], ids: list[str]) -> dict:
    refs, hyps = [], []
    for i in ids:
        r = normalize_text(rows[i]["ref"])
        if r:
            refs.append(r)
            hyps.append(normalize_text(rows[i]["hyp"]))
    o = jiwer.process_words(refs, hyps)
    n = sum(len(r.split()) for r in refs)
    return {"S": o.substitutions / n, "D": o.deletions / n, "I": o.insertions / n}


def paired_ci(off: dict, st: dict, ids: list[str]) -> tuple[float, float]:
    rng = random.Random(0)
    ds = []
    for _ in range(N_BOOT):
        pick = rng.choices(ids, k=len(ids))
        ds.append(A.wer_of(st, pick) - A.wer_of(off, pick))
    ds.sort()
    return ds[int(0.025 * N_BOOT)], ds[int(0.975 * N_BOOT) - 1]


def main() -> None:
    out = ["# Phase C: streaming vs offline (held-out speakers and sentences, 555 clips)\n",
           "Streaming = each clip replayed through the live pipeline: 100 ms chunks, energy VAD "
           "(threshold 200), endpoint after 600 ms silence, decode every 500 ms of speech, "
           "LocalAgreement-2, buffer trimmed past 10 s, committed text as prompt. Same model files, "
           "GPU (Kaggle T4) fp16, language=None. Δ = streaming − offline, 95% paired clip bootstrap.\n",
           "| model | offline WER | streaming WER | Δ [95% CI] | offline S/D/I | streaming S/D/I |",
           "|---|---|---|---|---|---|"]
    lat_rows, worst = [], {}
    for name, (off_p, st_p) in PAIRS.items():
        off, st = load(off_p), load(st_p)
        ids = sorted(off)
        assert sorted(st) == ids, name
        c_off = A.per_clip(list(off.values()), normalize_text)
        c_st = A.per_clip(list(st.values()), normalize_text)
        w_off, w_st = A.wer_of(c_off, ids), A.wer_of(c_st, ids)
        lo, hi = paired_ci(c_off, c_st, ids)
        o_off, o_st = ops(off, ids), ops(st, ids)
        fmt = lambda o: f"{o['S']:.3f} / {o['D']:.3f} / {o['I']:.3f}"
        out.append(f"| {name} | {w_off:.3f} | {w_st:.3f} | {w_st - w_off:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                   f"{fmt(o_off)} | {fmt(o_st)} |")

        s = latency_summary(list(st.values()))
        utt = [r["streaming"]["utterances"] for r in st.values()]
        lat_rows.append((name, s, utt))
        # clips where streaming hurts most, for the error notes
        gap = sorted(ids, key=lambda i: (c_st[i][0] - c_off[i][0]) if i in c_st else 0, reverse=True)
        worst[name] = [(i, off[i]["ref"], off[i]["hyp"], st[i]["hyp"], st[i]["streaming"]["utterances"])
                       for i in gap[:5]]
        # do clips split into several utterances lose more?
        multi = [i for i in ids if st[i]["streaming"]["utterances"] > 1]
        single = [i for i in ids if st[i]["streaming"]["utterances"] == 1]
        out.append(f"|  ↳ clips split into >1 utterance ({len(multi)}) | {A.wer_of(c_off, multi):.3f} | "
                   f"{A.wer_of(c_st, multi):.3f} | | | |")
        out.append(f"|  ↳ single-utterance clips ({len(single)}) | {A.wer_of(c_off, single):.3f} | "
                   f"{A.wer_of(c_st, single):.3f} | | | |")

    out += ["\n## Latency and compute (Kaggle T4, per clip)\n",
            "first partial = speech onset → first text on screen; final = endpoint → final text. "
            "RTF = total decode time / audio duration (streaming re-decodes the growing buffer "
            "every 500 ms, so it is much more work than one offline pass).\n",
            "| model | first partial p50 / p95 | final p50 / p95 | RTF | utterances per clip (mean, max) |",
            "|---|---|---|---|---|"]
    for name, s, utt in lat_rows:
        fp, fl = s["first_partial_latency_ms"], s["final_latency_ms"]
        out.append(f"| {name} | {fp['p50']:.0f} / {fp['p95']:.0f} ms | {fl['p50']:.0f} / {fl['p95']:.0f} ms | "
                   f"{s['rtf']:.2f} | {np.mean(utt):.2f}, {max(utt)} |")

    out.append("\n## Largest remaining streaming regressions (es, pipeline v3)\n")
    for i, ref, ho, hs, n in worst["es, pipeline v3 (aligned)"]:
        out += [f"* `{i}` ({n} utterance(s))", f"  * ref: {ref}", f"  * offline: {ho}", f"  * streaming: {hs}"]

    report = "\n".join(out) + "\n"
    (HERE / "stream_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
