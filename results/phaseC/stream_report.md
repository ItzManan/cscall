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

## Latency and compute (Kaggle T4, per clip)

first partial = speech onset → first text on screen; final = endpoint → final text. RTF = total decode time / audio duration (streaming re-decodes the growing buffer every 500 ms, so it is much more work than one offline pass).

| model | first partial p50 / p95 | final p50 / p95 | RTF | utterances per clip (mean, max) |
|---|---|---|---|---|
| whisper-small | 460 / 2943 ms | 239 / 2881 ms | 1.43 | 1.01, 3 |
| es (B1 LoRA) | 389 / 548 ms | 229 / 617 ms | 0.70 | 1.01, 3 |

## Largest streaming regressions (es)

* `AD13069` (1 utterance(s))
  * ref: may be वो सोच रहा है कि वह कैसे रेगिस्तान के अंदर आ गया और अब वो क्या करेगा जिससे वो इस रेगिस्तान से बाहर निकल सके और अपने
  * offline: maybe वो सोच रहा है कि वो कैसे इस रेगिस्तान के अंदर आ गया और अब वो क्या करेगा जिसे वो इस रेगिस्तान से बहार निकल सगे और अपने
  * streaming: maybe वो सोच रहा है कि वो क्या सिस एक इस तान के अंदर आ गया और आप आप वो क्या करे का जिस से वो इस से गिस seemed अं से बाफ गी रहा है कि और अपने ज़
* `AD13074` (1 utterance(s))
  * ref: दोनों ही खाना खा रहे हैं but एक शांति से खाना खा रहा है और कैमरे की तरफ देख रहा हैं दूसरा बच्चा रो रहा है irritate हो रहा है
  * offline: दोनो ही खाना खा रहे हैं but एक शांती से खाना खा रहा है और camere की तरफ देख रहा है। दूसरा बच्चा रो रहा है irritate हो रहा है
  * streaming: दोनो ही खाना खा रहे हैं but एक शांती से खाना खा रहा है और camry की तरफ देख रहा है दूसरा बच्चा रो रहा है irritate हो रहा है और camry की रहा है और camry और camry और camry और camry
* `AD31002` (1 utterance(s))
  * ref: क्योंकि यह मैं अपनी family के साथ celebrate करती हूं और यह हमारे घर में बहुत अच्छे से celebrate किया जाता है shopping कपड़े सब fruits वगैरा
  * offline: क्योंकि यह मैं अपनी फाम्री के साथ वो celebrate करती हूं और यह हमारे घर में बहुत अच्छे से celebrate किया जाता है शापी कपड़े सब fruits वगैरा
  * streaming: क्योंकि यह मापनी फैम्री के साथ साथ वो celebrate करती हूं और यह हमारे अच्छे से celebrate किया से celebrate किया जाता
* `AD31114` (1 utterance(s))
  * ref: सूरज अस्त होने पर वीर और दीया ने इस छुपी गुफा को ढूंढने की एक यात्रा पर निकलने का फैसला किया। After searching high and low उन्हें city के किनारे एक old
  * offline: सूरज अस्त होने पर वीर और दीयाने एक छुपी गुफा को ढूंढने की याद्रा पर निकलने का फैसला किया। after searching high and low उन्होंने city के किनारे एक old
  * streaming: सूरज अस्त होने पर वीर और दियाने एक शूपी गुफा को ढूनने की याद्रा पर का फैसला किया। After
* `AD31039` (1 utterance(s))
  * ref: मैं नहीं करती क्योंकि मुझे लगता है मेरे को delhi ने मुझे बहुत कुछ दिया है और वह बहुत लोगों को बहुत कुछ दे रही है तो we should
  * offline: मैं नहीं करती क्योंकि मिर को लगता है दाली ने मुझे बहुत कुछ लिया है और वो बहुत लोगो को बहुत कुछ दे रही है तो we should
  * streaming: मैं नहीं करती क्योंकि मिरे को लगता है दाली ने मुझे बहुत कुछ लिया है और वो बहुत लोगो को बहुत कुछ रिया तो we should और वो बहुत कुछ नहीं करती है
