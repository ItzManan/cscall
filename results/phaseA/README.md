# Phase A: are the fine-tuning numbers trustworthy?

## Findings

1. **HiACC's official split leaks.** All 24 test speakers are also train speakers, and
   29% of test clips (194/664) have a sentence that is in train exactly (127) or at
   ≥0.9 character similarity (67).
2. **The `kaggle-auto` LoRA gain is real on unseen sentences.** On the 470 test clips
   whose sentence is not in train: base whisper-small 0.530 WER → kaggle-auto 0.205
   (Δ +0.32, 95% speaker-bootstrap CI [+0.27, +0.38]). The June Colab run (trained
   with forced `language=hi`) did not move (0.521). See `phaseA_report.md`.
3. **It also holds for unseen speakers.** Retraining the same recipe with 4 speakers
   held out entirely (and any sentence they read removed from train, 1,582 train clips)
   gives **0.561 → 0.251 WER** on those 555 held-out clips (Δ +0.31, 95% CI
   [+0.28, +0.34]); every held-out speaker improves. See `holdout_report.md`.
4. **What the model learned is the transcription convention.** References write Hindi
   in Devanagari and English in Latin inside one sentence. Base Whisper almost never
   does (12/555 mixed-script outputs; it writes English words in Devanagari or emits
   Urdu script), the fine-tuned model matches the reference mix (208 vs 223).

## Files

| File | What |
|---|---|
| `run_evals.sh` | official-test-set eval of base / colab / kaggle-auto (CPU int8), saving per-clip hyps |
| `hyps_{base,colab,kaggle}.jsonl` | per-clip ref + hypothesis for the 664 official test clips |
| `analyze.py` | strict + loose WER, leakage subsets, speaker-bootstrap CIs, script census |
| `phaseA_report.md` | output of `analyze.py` |
| `holdout_run/` | Kaggle T4 run of `kaggle/job.py` (experiment `phaseA_holdout`): logs, per-clip hyps, split info |
| `holdout_report.md` | base vs held-out-trained model on unseen speakers + sentences |

## Reproduce

```bash
python scripts/make_speaker_holdout.py          # writes data/manifests/holdout/ (seed 0, 4 speakers)
./results/phaseA/run_evals.sh                   # official test set, needs data + output_model/
uv run python results/phaseA/analyze.py         # -> phaseA_report.md
# held-out retrain + eval runs on Kaggle: see kaggle/job.py with EXPERIMENT = "phaseA_holdout"
```

"Loose" WER folds romanized-Hindi spelling variants (vowel length, nasalisation,
aspiration, schwa deletion) on both sides; it bounds how much of the error is spelling
rather than wrong words. Strict WER is the repo's standard `normalize_text` metric.
