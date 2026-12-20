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
