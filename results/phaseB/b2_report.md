# Phase B1: held-out speakers and sentences (555 clips, speakers AD13, AD26, AD31, AD34)

Deltas are `es − model` (positive = model better than the Phase A LoRA). 95% CIs: paired clip bootstrap; [spk] = speaker bootstrap over only 4 speakers (coarse).


## Models

| name | what |
|---|---|
| base | whisper-small, zero-shot |
| turbo | whisper-large-v3-turbo, zero-shot |
| holdout | Phase A LoRA (q,v; r=32; lr 1e-3; 3 epochs; last checkpoint) |
| es | same LoRA, up to 6 epochs, best checkpoint by val loss |
| wide_es | LoRA on q,k,v,out,fc1,fc2; lr 5e-4; best by val loss |
| wide_es_specaug | wide_es + SpecAugment |
| es_wer | es, but best checkpoint (and early stopping) by val WER |
| turbo_wer | es_wer recipe on whisper-large-v3-turbo (batch 4 x accum 4) |

## Training (val = kept speakers' val clips, disjoint in sentence from train and eval)

| run | selected by | val metric by epoch | best epoch | epochs run | train time |
|---|---|---|---|---|---|
| es | loss | 1.006, 0.834, 0.801, 0.781, 0.805, 0.827 | 4 (0.781) | 6 | 66 min |
| wide_es | loss | 0.871, 0.734, 0.733, 0.769, 0.810 | 3 (0.733) | 5 | 62 min |
| wide_es_specaug | loss | 0.891, 0.728, 0.720, 0.707, 0.719, 0.722 | 4 (0.707) | 6 | 74 min |
| es_wer | wer | 0.274, 0.296, 0.235, 0.259, 0.255 | 3 (0.235) | 5 | 61 min |
| turbo_wer | wer | 0.182, 0.211, 0.180, 0.154, 0.156 | 4 (0.154) | 5 | 244 min |

## strict WER

| subset | n | base | turbo | holdout | es | wide_es | wide_es_specaug | es_wer | turbo_wer |
|---|---|---|---|---|---|---|---|---|---|
| all | 555 | 0.561 | 0.474 | 0.251 | 0.227 | 0.233 | 0.280 | 0.214 | 0.160 |
| cs=none | 172 | 0.193 | 0.090 | 0.102 | 0.115 | 0.107 | 0.095 | 0.099 | 0.084 |
| cs=low | 21 | 0.813 | 0.495 | 0.214 | 0.209 | 0.198 | 0.242 | 0.192 | 0.154 |
| cs=mid | 55 | 0.750 | 0.526 | 0.272 | 0.248 | 0.259 | 0.284 | 0.228 | 0.205 |
| cs=high | 307 | 0.635 | 0.591 | 0.299 | 0.261 | 0.272 | 0.343 | 0.251 | 0.177 |
| speaker AD13 | 89 | 0.697 | 0.585 | 0.239 | 0.212 | 0.247 | 0.279 | 0.211 | 0.147 |
| speaker AD26 | 165 | 0.389 | 0.286 | 0.203 | 0.159 | 0.179 | 0.251 | 0.172 | 0.114 |
| speaker AD31 | 137 | 0.508 | 0.399 | 0.251 | 0.229 | 0.226 | 0.281 | 0.213 | 0.167 |
| speaker AD34 | 164 | 0.610 | 0.573 | 0.288 | 0.276 | 0.260 | 0.298 | 0.242 | 0.190 |

strict, all clips, with CIs:

| model | WER [95% CI] | Δ vs es [clip CI] | Δ [spk CI] |
|---|---|---|---|
| base | 0.561 [0.530, 0.594] | -0.334 [-0.366, -0.306] | [-0.434, -0.248] |
| turbo | 0.474 [0.435, 0.515] | -0.247 [-0.285, -0.212] | [-0.331, -0.143] |
| holdout | 0.251 [0.231, 0.271] | -0.024 [-0.039, -0.011] | [-0.037, -0.015] |
| es | 0.227 [0.210, 0.245] | +0.000 [+0.000, +0.000] | [+0.000, +0.000] |
| wide_es | 0.233 [0.211, 0.256] | -0.006 [-0.026, +0.010] | [-0.029, +0.010] |
| wide_es_specaug | 0.280 [0.253, 0.308] | -0.053 [-0.077, -0.031] | [-0.078, -0.031] |
| es_wer | 0.214 [0.198, 0.231] | +0.013 [+0.003, +0.022] | [-0.005, +0.027] |
| turbo_wer | 0.160 [0.144, 0.176] | +0.067 [+0.054, +0.079] | [+0.051, +0.082] |

## loose WER

| subset | n | base | turbo | holdout | es | wide_es | wide_es_specaug | es_wer | turbo_wer |
|---|---|---|---|---|---|---|---|---|---|
| all | 555 | 0.508 | 0.444 | 0.218 | 0.202 | 0.207 | 0.246 | 0.192 | 0.136 |
| cs=none | 172 | 0.181 | 0.083 | 0.092 | 0.104 | 0.099 | 0.089 | 0.091 | 0.075 |
| cs=low | 21 | 0.709 | 0.374 | 0.179 | 0.179 | 0.162 | 0.201 | 0.156 | 0.106 |
| cs=mid | 55 | 0.704 | 0.463 | 0.241 | 0.220 | 0.227 | 0.253 | 0.203 | 0.172 |
| cs=high | 307 | 0.571 | 0.566 | 0.259 | 0.233 | 0.242 | 0.301 | 0.226 | 0.151 |
| speaker AD13 | 89 | 0.663 | 0.556 | 0.204 | 0.187 | 0.218 | 0.237 | 0.186 | 0.120 |
| speaker AD26 | 165 | 0.338 | 0.262 | 0.171 | 0.141 | 0.149 | 0.221 | 0.149 | 0.101 |
| speaker AD31 | 137 | 0.449 | 0.371 | 0.220 | 0.205 | 0.209 | 0.253 | 0.195 | 0.144 |
| speaker AD34 | 164 | 0.544 | 0.538 | 0.255 | 0.247 | 0.229 | 0.262 | 0.220 | 0.160 |

loose, all clips, with CIs:

| model | WER [95% CI] | Δ vs es [clip CI] | Δ [spk CI] |
|---|---|---|---|
| base | 0.508 [0.476, 0.543] | -0.305 [-0.338, -0.277] | [-0.420, -0.214] |
| turbo | 0.444 [0.405, 0.486] | -0.242 [-0.282, -0.206] | [-0.326, -0.137] |
| holdout | 0.218 [0.200, 0.237] | -0.016 [-0.027, -0.004] | [-0.024, -0.010] |
| es | 0.202 [0.185, 0.220] | +0.000 [+0.000, +0.000] | [+0.000, +0.000] |
| wide_es | 0.207 [0.185, 0.229] | -0.005 [-0.024, +0.011] | [-0.023, +0.012] |
| wide_es_specaug | 0.246 [0.221, 0.272] | -0.044 [-0.065, -0.023] | [-0.068, -0.022] |
| es_wer | 0.192 [0.175, 0.210] | +0.010 [+0.001, +0.019] | [-0.002, +0.022] |
| turbo_wer | 0.136 [0.121, 0.151] | +0.067 [+0.053, +0.079] | [+0.048, +0.083] |

## Output script

| model | devanagari | latin | devanagari+latin | urdu/arabic | urdu/arabic+latin | empty/other |
|---|---|---|---|---|---|---|
| reference | 160 | 172 | 223 | 0 | 0 | 0 |
| base | 303 | 198 | 12 | 38 | 1 | 3 |
| turbo | 174 | 242 | 30 | 101 | 1 | 7 |
| holdout | 150 | 197 | 208 | 0 | 0 | 0 |
| es | 166 | 174 | 215 | 0 | 0 | 0 |
| wide_es | 135 | 210 | 210 | 0 | 0 | 0 |
| wide_es_specaug | 126 | 250 | 179 | 0 | 0 | 0 |
| es_wer | 154 | 175 | 226 | 0 | 0 | 0 |
| turbo_wer | 173 | 170 | 212 | 0 | 0 | 0 |
