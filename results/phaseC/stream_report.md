# Phase C: streaming vs offline (held-out speakers and sentences, 555 clips)

Streaming = each clip replayed through the live pipeline: 100 ms chunks, energy VAD (threshold 200), endpoint after 600 ms silence, decode every 500 ms of speech, LocalAgreement-2, buffer trimmed past 10 s, committed text as prompt. Same model files, GPU (Kaggle T4) fp16, language=None. Δ = streaming − offline, 95% paired clip bootstrap.

| model | offline WER | streaming WER | Δ [95% CI] | offline S/D/I | streaming S/D/I |
|---|---|---|---|---|---|
| whisper-small | 0.561 | 0.626 | +0.065 [+0.036, +0.099] | 0.439 / 0.072 / 0.051 | 0.410 / 0.157 / 0.059 |
|  ↳ clips split into >1 utterance (4) | 0.521 | 1.408 | | | |
|  ↳ single-utterance clips (551) | 0.561 | 0.615 | | | |
| es (B1 LoRA) | 0.227 | 0.299 | +0.072 [+0.055, +0.088] | 0.162 / 0.029 / 0.035 | 0.183 / 0.057 / 0.059 |
|  ↳ clips split into >1 utterance (4) | 0.268 | 0.282 | | | |
|  ↳ single-utterance clips (551) | 0.226 | 0.299 | | | |
| es, pipeline v2 | 0.227 | 0.251 | +0.024 [+0.016, +0.034] | 0.162 / 0.029 / 0.035 | 0.171 / 0.032 / 0.049 |
|  ↳ clips split into >1 utterance (4) | 0.268 | 0.310 | | | |
|  ↳ single-utterance clips (551) | 0.226 | 0.250 | | | |
| es, v2 + tailcut | 0.227 | 0.252 | +0.025 [+0.016, +0.035] | 0.162 / 0.029 / 0.035 | 0.171 / 0.032 / 0.049 |
|  ↳ clips split into >1 utterance (4) | 0.268 | 0.310 | | | |
|  ↳ single-utterance clips (551) | 0.226 | 0.251 | | | |
| es, v2 + hst 2s | 0.227 | 0.251 | +0.025 [+0.016, +0.035] | 0.162 / 0.029 / 0.035 | 0.171 / 0.032 / 0.049 |
|  ↳ clips split into >1 utterance (4) | 0.268 | 0.310 | | | |
|  ↳ single-utterance clips (551) | 0.226 | 0.250 | | | |
| es, v2 + both | 0.227 | 0.251 | +0.024 [+0.016, +0.034] | 0.162 / 0.029 / 0.035 | 0.171 / 0.032 / 0.049 |
|  ↳ clips split into >1 utterance (4) | 0.268 | 0.310 | | | |
|  ↳ single-utterance clips (551) | 0.226 | 0.250 | | | |
| es, pipeline v3 (aligned) | 0.227 | 0.243 | +0.017 [+0.009, +0.024] | 0.162 / 0.029 / 0.035 | 0.169 / 0.032 / 0.042 |
|  ↳ clips split into >1 utterance (4) | 0.268 | 0.268 | | | |
|  ↳ single-utterance clips (551) | 0.226 | 0.243 | | | |
| turbo_wer (B2), pipeline v3 | 0.160 | 0.179 | +0.019 [+0.011, +0.029] | 0.114 / 0.016 / 0.030 | 0.118 / 0.023 / 0.037 |
|  ↳ clips split into >1 utterance (4) | 0.141 | 0.169 | | | |
|  ↳ single-utterance clips (551) | 0.160 | 0.179 | | | |

## Latency and compute (Kaggle T4, per clip)

first partial = speech onset → first text on screen; final = endpoint → final text. RTF = total decode time / audio duration (streaming re-decodes the growing buffer every 500 ms, so it is much more work than one offline pass).

| model | first partial p50 / p95 | final p50 / p95 | RTF | utterances per clip (mean, max) |
|---|---|---|---|---|
| whisper-small | 460 / 2943 ms | 239 / 2881 ms | 1.43 | 1.01, 3 |
| es (B1 LoRA) | 389 / 548 ms | 229 / 617 ms | 0.70 | 1.01, 3 |
| es, pipeline v2 | 388 / 540 ms | 229 / 513 ms | 0.60 | 1.01, 3 |
| es, v2 + tailcut | 387 / 541 ms | 228 / 507 ms | 0.61 | 1.01, 3 |
| es, v2 + hst 2s | 390 / 549 ms | 228 / 516 ms | 0.61 | 1.01, 3 |
| es, v2 + both | 389 / 551 ms | 228 / 514 ms | 0.61 | 1.01, 3 |
| es, pipeline v3 (aligned) | 392 / 545 ms | 235 / 518 ms | 0.62 | 1.01, 3 |
| turbo_wer (B2), pipeline v3 | 845 / 1135 ms | 647 / 821 ms | 1.18 | 1.01, 3 |

## Largest remaining streaming regressions (es, pipeline v3)

* `AD34094` (1 utterance(s))
  * ref: Veer and Diya. Veer बड़े भाई known for his curiosity and Diya छोटी बहन
  * offline: Veer and Diya Veer बड़े भाई known for his curiosity and Diya छोटी बहन admir for her creativity
  * streaming: We are at Diya. Veer बड़े भाई known for his curiosity and Diya छोटी बहन admir for her creative ज़ोटी ज़ोटी ज़ोटी
* `AD13069` (1 utterance(s))
  * ref: may be वो सोच रहा है कि वह कैसे रेगिस्तान के अंदर आ गया और अब वो क्या करेगा जिससे वो इस रेगिस्तान से बाहर निकल सके और अपने
  * offline: maybe वो सोच रहा है कि वो कैसे इस रेगिस्तान के अंदर आ गया और अब वो क्या करेगा जिसे वो इस रेगिस्तान से बहार निकल सगे और अपने
  * streaming: maybe वो सोच रहा है कि वो कैसी इस इस इस तान के अंदर आ गया और अप वो क्या करेगा का जिसे वो इस रेगिस्तान से बाहर निकल सके और अपने
* `AD31070` (1 utterance(s))
  * ref: but still अगर वो नहीं भरे होते तब भी मुझे अच्छे लगते है।
  * offline: but still अजल वो नहीं भारे होते हैं तब भी मुझे अच्छे लगते।
  * streaming: but still अजल वो नहीं भी पहरे होते तब हैं।
* `AD26126` (1 utterance(s))
  * ref: The Wizard welcomed them
  * offline: the wizard will come
  * streaming: the wizard will come the wizard will come
* `AD13020` (1 utterance(s))
  * ref: और money heist में जो मुझे सबसे अच्छा character लगा वो था professor का
  * offline: और मनी हीष्ट में जो उन्होंसे इच्छा character लगा वो था professor का
  * streaming: और मनी हीष्ट में जो उन्होंसे प्रे सब से अच्छा था professor का
