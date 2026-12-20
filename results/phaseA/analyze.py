"""Phase A analysis: is the kaggle-auto WER gain real, or train/test leakage + script luck?

Reads results/phaseA/hyps_<model>.jsonl (written by `cscall baseline --hyps-out`) and reports:
  * strict WER (the repo's normalize_text, same as every earlier result)
  * loose WER (strict + spelling folding of romanized Hindi, e.g. kahaaM ~ kahan)
  * the same split by test clips whose sentence (exact or >=0.9 similar) appears in train
  * 95% CIs from a speaker-clustered bootstrap, and paired CIs for model deltas
  * which script each model writes in (Devanagari / Urdu-Arabic / Latin)

Usage: uv run python results/phaseA/analyze.py [model ...]   (default: base colab kaggle)
"""
import difflib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

from cscall.normalize import normalize_text

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TRAIN = ROOT / "data/manifests/codeswitch_train.jsonl"
N_BOOT = 1000
SEED = 0

_DEV = re.compile(r"[\u0900-\u097F]")
_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN = re.compile(r"[A-Za-z]")


def text_key(t: str) -> str:
    t = unicodedata.normalize("NFC", t.lower())
    t = "".join(c for c in t if not unicodedata.category(c).startswith("P"))
    return " ".join(t.split())


def overlap_ids(test_rows: list[dict]) -> set[str]:
    """Test clip ids whose reference sentence is in train exactly or at >=0.9 similarity."""
    train = {text_key(json.loads(l)["text"]) for l in TRAIN.open(encoding="utf-8")}
    out = set()
    for r in test_rows:
        k = text_key(r["ref"])
        if k in train or any(
            difflib.SequenceMatcher(None, k, s).quick_ratio() >= 0.9
            and difflib.SequenceMatcher(None, k, s).ratio() >= 0.9
            for s in train
        ):
            out.add(r["id"])
    return out


# Folding so that Devanagari refs (romanized to ITRANS) and Latin "Hinglish" hyps meet
# halfway. Case-sensitive ITRANS marks are folded only on romanized Devanagari tokens;
# the lowercase folds (vowel length, aspiration, w/v, doubles...) apply to every token,
# so English words are still compared with each other, just with spelling slack.
_ITRANS_SUBS = [
    (r"\.n|\.N|~n|\.m|M|\.h|\.a|\^", ""),
    (r"R\^?i|RRi", "ri"), (r"Sh|S", "sh"), (r"chh|Ch", "ch"),
    (r"A", "aa"), (r"I", "ii"), (r"U", "uu"), (r"x", "ksh"),
]
_LOWER_SUBS = [
    (r"shh", "sh"), (r"([kgcjtdpbs])h", r"\1"),
    (r"aa", "a"), (r"ii|ee", "i"), (r"uu|oo", "u"), (r"ai|ei", "e"), (r"au|ou", "o"),
    (r"w", "v"), (r"z", "j"), (r"q", "k"), (r"f", "p"),
    (r"([aeiou])n(?=[^aeiou]|$)", r"\1"),  # nasalisation: kahan ~ kaha, pahunch ~ pahuch
    (r"([aeiou])h$", r"\1"),               # voh ~ vo, yeh ~ ye
    (r"(.)\1+", r"\1"),
]


def loose(text: str) -> str:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    t = unicodedata.normalize("NFC", text or "")
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    toks = []
    for tok in t.split():
        if _DEV.search(tok):
            ends_in_consonant = bool(re.search(r"[\u0915-\u0939\u0958-\u095F]$", tok))
            tok = tok.replace("\u0911", "o").replace("\u0949", "o")  # ऑ / ॉ (borrowed "o")
            tok = transliterate(tok, sanscript.DEVANAGARI, sanscript.ITRANS)
            if ends_in_consonant and tok.endswith("a"):
                tok = tok[:-1]  # Hindi schwa deletion: जब -> jab, not jaba
            for pat, rep in _ITRANS_SUBS:
                tok = re.sub(pat, rep, tok)
        tok = tok.lower()
        for pat, rep in _LOWER_SUBS:
            tok = re.sub(pat, rep, tok)
        tok = re.sub(r"[^\w]", "", tok)
        if tok:
            toks.append(tok)
    return " ".join(toks)


def counts(refs: list[str], hyps: list[str]) -> tuple[int, int]:
    """(edit errors, reference words) so corpus WER can be bootstrapped by summing."""
    refs2, hyps2 = [], []
    for r, h in zip(refs, hyps):
        if r.strip():
            refs2.append(r)
            hyps2.append(h)
    o = jiwer.process_words(refs2, hyps2)
    return o.substitutions + o.deletions + o.insertions, sum(len(r.split()) for r in refs2)


def per_clip(rows: list[dict], norm) -> dict[str, tuple[int, int]]:
    out = {}
    for r in rows:
        ref, hyp = norm(r["ref"]), norm(r["hyp"])
        if not ref:
            continue
        out[r["id"]] = counts([ref], [hyp])
    return out


def wer_of(clips: dict[str, tuple[int, int]], ids) -> float:
    e = sum(clips[i][0] for i in ids if i in clips)
    n = sum(clips[i][1] for i in ids if i in clips)
    return e / n if n else float("nan")


def speaker_bootstrap(clip_sets: list[dict], ids: list[str], spk: dict[str, str]):
    """Resample speakers with replacement; return 95% CI for each model and for deltas vs model 0."""
    by_spk = defaultdict(list)
    for i in ids:
        by_spk[spk[i]].append(i)
    speakers = sorted(by_spk)
    rng = random.Random(SEED)
    samples = [[] for _ in clip_sets]
    deltas = [[] for _ in clip_sets]
    for _ in range(N_BOOT):
        pick = [i for s in rng.choices(speakers, k=len(speakers)) for i in by_spk[s]]
        ws = [wer_of(c, pick) for c in clip_sets]
        for m, w in enumerate(ws):
            samples[m].append(w)
            deltas[m].append(ws[0] - w)

    def ci(xs):
        xs = sorted(xs)
        return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]

    return [ci(s) for s in samples], [ci(d) for d in deltas]


def script_of(text: str) -> str:
    d, a, l = bool(_DEV.search(text)), bool(_ARABIC.search(text)), bool(_LATIN.search(text))
    if a:
        return "urdu/arabic" + ("+latin" if l else "")
    if d and l:
        return "devanagari+latin"
    if d:
        return "devanagari"
    if l:
        return "latin"
    return "empty/other"


def main(models: list[str]) -> None:
    rows = {m: [json.loads(l) for l in (HERE / f"hyps_{m}.jsonl").open(encoding="utf-8")] for m in models}
    base_rows = rows[models[0]]
    for m in models[1:]:
        assert [r["id"] for r in rows[m]] == [r["id"] for r in base_rows], f"{m}: clip order differs"
    spk = {r["id"]: r["speaker"] for r in base_rows}
    bucket = {r["id"]: r["cs_bucket"] for r in base_rows}
    ov = overlap_ids(base_rows)
    all_ids = [r["id"] for r in base_rows]
    subsets = {
        "all": all_ids,
        "sentence-in-train": [i for i in all_ids if i in ov],
        "clean (sentence not in train)": [i for i in all_ids if i not in ov],
    }
    for b in ("none", "low", "mid", "high"):
        subsets[f"clean, cs={b}"] = [i for i in all_ids if i not in ov and bucket[i] == b]

    out = [f"# Phase A re-evaluation ({len(all_ids)} HiACC test clips, {len(ov)} with sentence in train)\n"]
    out.append(f"Models: {', '.join(models)} (first is the reference for deltas). "
               f"CIs: 95%, speaker-clustered bootstrap, {N_BOOT} resamples.\n")
    for metric, norm in (("strict", normalize_text), ("loose", loose)):
        clips = [per_clip(rows[m], norm) for m in models]
        out.append(f"\n## {metric} WER\n")
        hdr = "| subset | n | " + " | ".join(models) + " | " + " | ".join(f"Δ {m}" for m in models[1:]) + " |"
        out.append(hdr)
        out.append("|" + "---|" * (2 + 2 * len(models) - 1))
        for name, ids in subsets.items():
            cis, dcis = speaker_bootstrap(clips, ids, spk)
            cells = [f"{wer_of(c, ids):.3f} [{lo:.3f}, {hi:.3f}]" for c, (lo, hi) in zip(clips, cis)]
            dcells = [
                f"{wer_of(clips[0], ids) - wer_of(clips[k], ids):+.3f} [{dcis[k][0]:+.3f}, {dcis[k][1]:+.3f}]"
                for k in range(1, len(models))
            ]
            out.append(f"| {name} | {len(ids)} | " + " | ".join(cells + dcells) + " |")

    out.append("\n## Output script\n")
    out.append("| model | " + " | ".join(["devanagari", "latin", "devanagari+latin", "urdu/arabic", "urdu/arabic+latin", "empty/other"]) + " |")
    out.append("|---|---|---|---|---|---|---|")
    for m in ["reference"] + models:
        src = base_rows if m == "reference" else rows[m]
        c = Counter(script_of(r["ref"] if m == "reference" else r["hyp"]) for r in src)
        out.append(f"| {m} | " + " | ".join(str(c.get(k, 0)) for k in
                   ["devanagari", "latin", "devanagari+latin", "urdu/arabic", "urdu/arabic+latin", "empty/other"]) + " |")
    report = "\n".join(out) + "\n"
    (HERE / "phaseA_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main(sys.argv[1:] or ["base", "colab", "kaggle"])
