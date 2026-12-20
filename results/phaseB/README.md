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

## B2: pick checkpoints by val WER; LoRA on large-v3-turbo

Kernel `itzmanan/cscall-phaseb2` trained both (small 61 min, turbo 4 h on T4 x2); the CT2
export then failed (transformers v5 renamed `preprocessor_config.json`), so
`itzmanan/cscall-phaseb2-export` exported the saved merged models and evaluated them without
retraining. Spec `kaggle/experiments/phaseB2.json`; outputs `b2_run/out/`; tables in
[`b2_report.md`](b2_report.md) (`uv run python results/phaseB/analyze.py es b2_report.md`).

| model | strict WER [95% CI] | vs es [paired clip CI] | loose WER |
|---|---|---|---|
| whisper-small, zero-shot | 0.561 | −0.334 | 0.508 |
| es (B1 best) | 0.227 [0.210, 0.245] | — | 0.202 |
| es_wer: es selected by val WER | 0.214 [0.198, 0.231] | +0.013 [+0.003, +0.022] | 0.192 |
| **turbo_wer**: es_wer recipe on large-v3-turbo | **0.160** [0.144, 0.176] | **+0.067** [+0.054, +0.079] | **0.136** |

* **Fine-tuning large-v3-turbo is the biggest win since Phase A**: 0.227 → 0.160 (−30%
  relative), significant under clip and speaker resampling, better on every held-out speaker
  (AD13 0.147, AD26 0.114, AD31 0.167, AD34 0.190) and every code-switch bucket, most on
  heavily mixed speech (cs=high 0.261 → 0.177). Zero-shot turbo wrote Urdu script on 101/555
  clips; the fine-tuned one on none, and its script mix matches the references (173/170/212
  Devanagari/Latin/mixed vs 160/172/223).
* **Selecting by val WER beats val loss** a little on small (0.227 → 0.214; the clip CI
  excludes zero, the 4-speaker CI does not). It also picked epoch 3, where loss picked 4.
* End to end on unseen speakers and sentences: whisper-small zero-shot 0.561 → fine-tuned
  turbo 0.160 (−71%).

Cost: turbo is ~4x slower to train (49 s/step vs 12 s) and larger to serve (CT2 fp16 ~1.6 GB
vs ~0.5 GB); its streaming latency on a T4 is not measured yet.
