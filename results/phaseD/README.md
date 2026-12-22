# Phase D: more speakers, and a stricter test

## The test set was easier than claimed

297 of the 1,582 training clips share a five-word phrase with a held-out clip: the speakers are new,
but they read the same stories. `scripts/strict_eval_ids.py` lists the held-out clips that share no
phrase with any training clip (318 of 555). **Use the strict column when quoting results.**

## D1: train with the language token, add speakers

| Model | Training clips | WER, all 555 | WER, strict 318 | Change vs B2 (all) | Change vs B2 (strict) |
|---|---|---|---|---|---|
| B2 turbo | 1,582 adult | 0.160 | 0.183 | | |
| B2 turbo decoded with `hi` | same | 0.163 | 0.186 | +0.004 [+0.001, +0.007] | +0.003 [-0.001, +0.009] |
| + children, `hi` token | 2,975 | 0.149 | **0.172** | -0.011 [-0.020, -0.001] | -0.011 [-0.024, +0.002] |
| + children + MUCS, `hi` token | 4,975 | **0.149** | 0.173 | -0.011 [-0.022, -0.001] | -0.011 [-0.026, +0.005] |

Brackets are 95% intervals from a paired bootstrap over clips within speakers (`scripts/compare_runs.py`).

- Overall the gain is real but small, about 7% fewer errors. On the strict clips it is the same size,
  but the interval includes zero.
- The gain comes from training, not from the decode setting: B2 gets slightly worse with `hi`.
- The language token and the children's speech changed together, so their effects are not separated.
- 2,000 clips of MUCS lecture speech added nothing measurable on top of the children's speech.
- The children + MUCS model is kept because its validation WER was lower (0.154 vs 0.157).
- Only four speakers are held out, so these intervals do not cover how much new speakers vary.
