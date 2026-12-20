# Phase B: improving the model, measured on held-out speakers and sentences

Every number here is on the split from `scripts/make_speaker_holdout.py` (seed 0): 4 speakers
(AD13, AD26, AD31, AD34) never seen in training, 555 clips whose sentences are also absent
from train. Phase A's LoRA scores **0.251** strict WER there (whisper-small zero-shot: 0.561).

## B1: early stopping, wider LoRA, SpecAugment, and a bigger zero-shot model

Kaggle kernel `itzmanan/cscall-phaseb1` (T4 x2, ~4.5 h), spec `kaggle/experiments/phaseB1.json`.
Raw outputs in `b1_run/out/`; full tables in [`b1_report.md`](b1_report.md)
(`uv run python results/phaseB/analyze.py`).

| model | strict WER [95% CI] | vs Phase A LoRA [paired clip CI] |
|---|---|---|
| whisper-small, zero-shot | 0.561 [0.530, 0.594] | −0.310 |
| whisper-large-v3-turbo, zero-shot | 0.474 [0.435, 0.515] | −0.223 |
| Phase A LoRA (3 epochs, last checkpoint) | 0.251 [0.231, 0.271] | — |
| **es**: same LoRA, best-of-6 epochs by val loss | **0.227** [0.210, 0.245] | **+0.024** [+0.011, +0.039] |
| wide_es: LoRA on all attention + MLP, lr 5e-4 | 0.233 [0.211, 0.256] | +0.018 [−0.002, +0.036] |
| wide_es_specaug: wide_es + SpecAugment | 0.280 [0.253, 0.308] | −0.029 [−0.051, −0.008] |

What this says:

* **Picking the checkpoint on a held-out val set is a small, real gain** (0.251 → 0.227, −10%
  relative; the paired CI excludes zero under both clip and speaker resampling). Val loss bottoms
  out at epoch 4 and rises after, so Phase A's fixed 3 epochs was slightly early.
* **Adapting more of the network does not help** at this data size (1582 clips): wide LoRA
  reaches a lower val loss sooner but the same WER as `es`.
* **Val loss and WER disagree.** SpecAugment has the *lowest* val loss (0.707) and the *worst*
  WER. Its outputs drift to Latin script (250 Latin-only outputs vs 172 in the references,
  179 mixed vs 223), and script is what WER is most sensitive to here (see Phase A). Selecting
  checkpoints by val WER instead of loss is the obvious fix.
* **large-v3-turbo is much stronger acoustically** but writes the wrong script: it is the best
  model on monolingual clips (cs=none 0.090 vs 0.115 for `es`) yet produces Urdu script on
  101/555 clips. A LoRA on turbo should get both: its acoustics plus the learned script
  convention.
