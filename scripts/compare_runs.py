"""WER of several runs on the same held-out clips, overall and on the clips sharing no phrase with
training, with a speaker-stratified paired bootstrap against the first run.

python scripts/compare_runs.py NAME=hyps.jsonl NAME=hyps.jsonl ...
"""
import json
import sys

import jiwer
import numpy as np

from cscall.normalize import normalize_text as N


def errors(path):
    out = {}
    for r in map(json.loads, open(path)):
        ref = N(r["ref"])
        if ref:
            m = jiwer.process_words(ref, N(r["hyp"]))
            out[r["id"]] = (m.substitutions + m.deletions + m.insertions, len(ref.split()), r["speaker"])
    return out


if __name__ == "__main__":
    runs = {k: errors(p) for k, p in (a.split("=", 1) for a in sys.argv[1:])}
    strict = set(json.load(open("data/manifests/holdout/eval_strict_ids.json")))
    base = next(iter(runs))
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    rng = np.random.default_rng(0)
    for name, keep in (("all", ids), ("strict", [i for i in ids if i in strict]), ("overlap", [i for i in ids if i not in strict])):
        spk = np.array([runs[base][i][2] for i in keep])
        groups = [np.flatnonzero(spk == s) for s in np.unique(spk)]
        n = np.array([runs[base][i][1] for i in keep])
        e = {k: np.array([r[i][0] for i in keep]) for k, r in runs.items()}
        w = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(2000)]
        print(f"\n{name}: {len(keep)} clips, {len(groups)} speakers")
        for k in runs:
            b = np.array([e[k][x].sum() / n[x].sum() for x in w])
            d = b - np.array([e[base][x].sum() / n[x].sum() for x in w])
            better = sum(e[k][g].sum() < e[base][g].sum() for g in groups)
            worse = sum(e[k][g].sum() > e[base][g].sum() for g in groups)
            print(f"  {k:18s} WER {e[k].sum() / n.sum():.4f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}]"
                  f"  vs {base} {(e[k].sum() - e[base].sum()) / n.sum():+.4f} [{np.quantile(d, .025):+.4f}, {np.quantile(d, .975):+.4f}]"
                  f"  speakers better/worse {better}/{worse}")
