# Phase C: streaming vs offline

How much accuracy does the live pipeline give up compared with transcribing the whole clip
at once, and how fast is it? `cscall baseline --streaming` replays each clip through the
same session the live server uses (100 ms chunks, energy VAD, 600 ms endpoint, a decode per
500 ms of speech, LocalAgreement-2, buffer trimming past 10 s) and scores it with the same
WER code. Run on Kaggle (T4), 555 held-out clips (4 unseen speakers, unseen sentences).
Tables: [`stream_report.md`](stream_report.md) (`uv run python results/phaseC/analyze.py`).

## Run 1 (`kaggle/experiments/phaseC_stream.json`, pipeline v1)

| model | offline WER | streaming WER | Δ [95% CI] | first text p50 / p95 | final text p50 / p95 | RTF |
|---|---|---|---|---|---|---|
| whisper-small | 0.561 | 0.626 | +0.065 [+0.036, +0.099] | 460 / 2943 ms | 239 / 2881 ms | 1.43 |
| es (B1 LoRA) | 0.227 | 0.299 | +0.072 [+0.055, +0.088] | 389 / 548 ms | 229 / 617 ms | 0.70 |

The fine-tuned model is fast enough to stream on a T4 (RTF 0.70 including the repeated
decodes; text appears ~0.4 s after speech starts and is final ~0.23 s after it stops), but
streaming cost 7 WER points. Deletions and insertions both doubled. Two causes, both bugs:

* **Prompting with audible text.** The decoder prompt was all text committed so far in the
  utterance, but for clips under 10 s nothing is trimmed, so those words were still in the
  audio. Whisper then repeats them: "… irritate हो रहा है और camry की रहा है और camry और camry".
  The prompt should only carry text whose audio has been cut from the buffer.
* **Splicing out quiet audio.** The session dropped every chunk under the energy threshold,
  including quiet consonants and short pauses inside a sentence (रेगिस्तान → "इस तान").
  The streaming gap grows with how much audio was dropped: +0.042 for clips with nothing
  dropped, +0.108 for the quarter with 6–27% dropped; the quietest speaker (AD13) loses most.

Also fixed while building this: utterances lost their first 100–200 ms (audio before the
endpoint detector confirmed speech was discarded); a 300 ms pre-roll now keeps it.

## Run 2 (`kaggle/experiments/phaseC2_stream.json`, pipeline v2: both fixes)

| model | offline WER | streaming WER | Δ [95% CI] | first text p50 / p95 | final text p50 / p95 | RTF |
|---|---|---|---|---|---|---|
| es, pipeline v1 | 0.227 | 0.299 | +0.072 [+0.055, +0.088] | 389 / 548 ms | 229 / 617 ms | 0.70 |
| **es, pipeline v2** | 0.227 | **0.251** | **+0.024** [+0.016, +0.034] | 388 / 540 ms | 229 / 513 ms | 0.60 |

The two fixes remove two thirds of the streaming penalty: streamed output is now as accurate
as the Phase A model was offline, with text on screen ~0.4 s after speech starts and the
final transcript ~0.23 s after it stops, at 0.6x real time on a T4.

What is left is mostly insertions (0.035 offline → 0.049 streamed): on the final decode
Whisper sometimes keeps going past the end of speech ("… मंदिर है और अगर लिए पुड़ी है।",
"… creative ज़ोटी ज़ोटी ज़ोटी"). Next to try: drop final words timed after the last speech
chunk, or faster-whisper's `hallucination_silence_threshold`.

## Run 3 (`kaggle/experiments/phaseC3_halluc.json`): decode-side options, no effect

| es streaming variant | WER | vs v2 [paired clip CI] | clips changed |
|---|---|---|---|
| v2 | 0.251 | | |
| + drop words timed after the audio (`tailcut`) | 0.251 | +0.001 [−0.002, +0.003] | 5 |
| + `hallucination_silence_threshold` 2 s | 0.251 | +0.000 [−0.002, +0.002] | 6 |
| + both | 0.251 | +0.000 [−0.001, +0.001] | 2 |

The extra words are not timed past the end of the audio and there are no long silences for
the threshold to act on. Looking at them again, most are stitching errors, not Whisper
hallucinations: "बहुत बहुत", "की की", "क्या क्या", "इस इस इस". LocalAgreement found the
uncommitted tail of each new hypothesis by *counting* committed words; when a later decode
drops, adds or merges an earlier word, the slice shifts and a committed word is emitted
again (or a new one is lost). Pipeline v3 finds the committed words' end by aligning them.

## Run 4 (`kaggle/experiments/phaseC4_align.json`, pipeline v3: aligned LocalAgreement)

| es streaming | WER | Δ vs offline 0.227 [95% CI] | vs v2 [paired CI] | clips with a word repeated back-to-back |
|---|---|---|---|---|
| offline (reference) | 0.227 | | | 20 |
| pipeline v2 | 0.251 | +0.024 [+0.016, +0.034] | | 37 |
| **pipeline v3** | **0.243** | **+0.017** [+0.009, +0.024] | −0.008 [−0.014, −0.003] | 17 |

Aligning instead of counting fixes the stitching repeats (36 clips change: 32 better, 4
worse; insertions 0.049 → 0.042), with latency unchanged (first text 392 ms p50, final 235 ms
p50, RTF 0.62). Across the three fixes the streaming penalty went from +0.072 to +0.017 WER,
and the live server runs the same session code, so it gets them too.

## Run 5 (`kaggle/experiments/phaseC5_turbo_stream.json`): the B2 turbo model through pipeline v3

| turbo_wer (LoRA on large-v3-turbo) | WER | Δ vs offline [95% CI] | first text p50 / p95 | final p50 / p95 | RTF |
|---|---|---|---|---|---|
| offline | 0.160 | | | | |
| streaming, pipeline v3 | **0.179** | +0.019 [+0.011, +0.029] | 845 / 1135 ms | 647 / 821 ms | **1.18** |
| (es, pipeline v3, for comparison) | 0.243 | +0.017 | 392 / 545 ms | 235 / 518 ms | 0.62 |

Turbo streams with the same small penalty as es (+0.019 vs +0.017 WER), so streamed turbo
(0.179) beats offline es (0.227). The cost is compute: re-decoding the growing buffer every
500 ms takes 1.18× the audio duration on a T4, so one T4 cannot keep up with even one live
turbo stream at this step size, and text appears about twice as late. Options for a live
turbo deployment: a longer decode step (e.g. 1 s), int8 weights, or a faster GPU;
es stays the choice for a single T4.
