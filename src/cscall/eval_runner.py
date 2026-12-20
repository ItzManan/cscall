"""Run a transcriber over a manifest and compute baseline metrics.

The transcriber is injected as a callable (audio_path -> text) so this module is
testable without loading a model and so the same runner serves baseline and
fine-tuned models in later phases.
"""
import json
import sys
import time
from collections import defaultdict
from typing import Callable, Optional

from cscall.manifest import Utterance
from cscall.metrics import score

# A transcriber returns the hypothesis, or (hypothesis, extra per-clip fields) such as
# streaming latency; extras are stored in the hyps file next to ref/hyp.
Transcriber = Callable[[str], "str | tuple[str, dict]"]

# Utterance attributes that make sense as breakdown dimensions.
GROUPABLE_FIELDS = ("speaker", "lang", "accent", "cs_density", "cs_bucket")


def run_eval(
    utterances: list[Utterance],
    transcribe: Transcriber,
    group_by: Optional[str] = None,
    hyps_out: Optional[str] = None,
    progress_every: int = 25,
    resume: bool = False,
) -> dict:
    """Transcribe every utterance, return overall (and optionally grouped) metrics.

    If hyps_out is given, also write one JSONL row per clip (id, metadata, ref,
    raw hyp) so results can be re-scored or analysed without re-decoding. Rows are
    flushed as each clip finishes, and progress goes to stderr every progress_every
    clips, so a long or interrupted run still leaves usable output. With resume=True,
    clips already present in hyps_out are reused instead of decoded again.
    """
    if group_by is not None and group_by not in GROUPABLE_FIELDS:
        raise ValueError(
            f"group_by must be one of {GROUPABLE_FIELDS}, got {group_by!r}"
        )
    refs = [u.text for u in utterances]
    hyps: list[str] = []
    done: dict[str, dict] = {}
    if resume and hyps_out:
        try:
            with open(hyps_out, encoding="utf-8") as prev:
                for line in prev:
                    try:
                        row = json.loads(line)
                        row["hyp"]  # noqa: B018 - must be present
                        done[row["id"]] = row
                    except (ValueError, KeyError):
                        break  # truncated last line from a killed run
        except FileNotFoundError:
            pass
    fh = open(hyps_out, "w", encoding="utf-8") if hyps_out else None
    t0 = time.monotonic()
    reused = 0
    try:
        for i, u in enumerate(utterances, 1):
            if u.id in done:
                row = done[u.id]
                hyp = row["hyp"]
                reused += 1
            else:
                result = transcribe(u.audio_path)
                hyp, extra = result if isinstance(result, tuple) else (result, {})
                row = {
                    "id": u.id,
                    "audio_path": u.audio_path,
                    "speaker": u.speaker,
                    "cs_bucket": u.cs_bucket,
                    "ref": u.text,
                    "hyp": hyp,
                    **extra,
                }
            hyps.append(hyp)
            if fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            if progress_every and (i % progress_every == 0 or i == len(utterances)):
                print(
                    f"[eval] {i}/{len(utterances)} clips ({reused} reused), "
                    f"{time.monotonic() - t0:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if fh:
            fh.close()
    report = {"overall": score(refs, hyps)}

    if group_by:
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, u in enumerate(utterances):
            key = getattr(u, group_by)
            buckets[str(key)].append(i)
        report["groups"] = {
            key: score([refs[i] for i in idxs], [hyps[i] for i in idxs])
            for key, idxs in buckets.items()
        }
    return report


def render_markdown(report: dict) -> str:
    """Render a report dict as a markdown results table."""
    lines = ["| Group | WER | CER | N |", "|---|---|---|---|"]
    o = report["overall"]
    lines.append(f"| **overall** | {o['wer']:.3f} | {o['cer']:.3f} | {o['n']} |")
    for key, m in sorted(report.get("groups", {}).items()):
        lines.append(f"| {key} | {m['wer']:.3f} | {m['cer']:.3f} | {m['n']} |")
    return "\n".join(lines)
