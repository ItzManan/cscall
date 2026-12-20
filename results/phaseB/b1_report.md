# Phase B1: held-out speakers and sentences (555 clips, speakers AD13, AD26, AD31, AD34)

Deltas are `holdout − model` (positive = model better than the Phase A LoRA). 95% CIs: paired clip bootstrap; [spk] = speaker bootstrap over only 4 speakers (coarse).


## Models

| name | what |
|---|---|
| base | whisper-small, zero-shot |
| turbo | whisper-large-v3-turbo, zero-shot |
| holdout | Phase A LoRA (q,v; r=32; lr 1e-3; 3 epochs; last checkpoint) |
| es | same LoRA, up to 6 epochs, best checkpoint by val loss |
| wide_es | LoRA on q,k,v,out,fc1,fc2; lr 5e-4; best by val loss |
| wide_es_specaug | wide_es + SpecAugment |

## Training (val = kept speakers' val clips, disjoint in sentence from train and eval)

| run | val loss by epoch | best epoch | epochs run | train time |
|---|---|---|---|---|
| es | 1.006, 0.834, 0.801, 0.781, 0.805, 0.827 | 4 (0.781) | 6 | 66 min |
| wide_es | 0.871, 0.734, 0.733, 0.769, 0.810 | 3 (0.733) | 5 | 62 min |
| wide_es_specaug | 0.891, 0.728, 0.720, 0.707, 0.719, 0.722 | 4 (0.707) | 6 | 74 min |

## strict WER

| subset | n | base | turbo | holdout | es | wide_es | wide_es_specaug |
|---|---|---|---|---|---|---|---|
| all | 555 | 0.561 | 0.474 | 0.251 | 0.227 | 0.233 | 0.280 |
| cs=none | 172 | 0.193 | 0.090 | 0.102 | 0.115 | 0.107 | 0.095 |
| cs=low | 21 | 0.813 | 0.495 | 0.214 | 0.209 | 0.198 | 0.242 |
| cs=mid | 55 | 0.750 | 0.526 | 0.272 | 0.248 | 0.259 | 0.284 |
| cs=high | 307 | 0.635 | 0.591 | 0.299 | 0.261 | 0.272 | 0.343 |
| speaker AD13 | 89 | 0.697 | 0.585 | 0.239 | 0.212 | 0.247 | 0.279 |
| speaker AD26 | 165 | 0.389 | 0.286 | 0.203 | 0.159 | 0.179 | 0.251 |
| speaker AD31 | 137 | 0.508 | 0.399 | 0.251 | 0.229 | 0.226 | 0.281 |
| speaker AD34 | 164 | 0.610 | 0.573 | 0.288 | 0.276 | 0.260 | 0.298 |

strict, all clips, with CIs:

| model | WER [95% CI] | Δ vs holdout [clip CI] | Δ [spk CI] |
|---|---|---|---|
| base | 0.561 [0.530, 0.594] | -0.310 [-0.340, -0.281] | [-0.403, -0.212] |
| turbo | 0.474 [0.435, 0.515] | -0.223 [-0.262, -0.186] | [-0.312, -0.107] |
| holdout | 0.251 [0.231, 0.271] | +0.000 [+0.000, +0.000] | [+0.000, +0.000] |
| es | 0.227 [0.210, 0.245] | +0.024 [+0.011, +0.039] | [+0.015, +0.037] |
| wide_es | 0.233 [0.211, 0.256] | +0.018 [-0.002, +0.036] | [+0.002, +0.027] |
| wide_es_specaug | 0.280 [0.253, 0.308] | -0.029 [-0.051, -0.008] | [-0.043, -0.016] |

## loose WER

| subset | n | base | turbo | holdout | es | wide_es | wide_es_specaug |
|---|---|---|---|---|---|---|---|
| all | 555 | 0.508 | 0.444 | 0.218 | 0.202 | 0.207 | 0.246 |
| cs=none | 172 | 0.181 | 0.083 | 0.092 | 0.104 | 0.099 | 0.089 |
| cs=low | 21 | 0.709 | 0.374 | 0.179 | 0.179 | 0.162 | 0.201 |
| cs=mid | 55 | 0.704 | 0.463 | 0.241 | 0.220 | 0.227 | 0.253 |
| cs=high | 307 | 0.571 | 0.566 | 0.259 | 0.233 | 0.242 | 0.301 |
| speaker AD13 | 89 | 0.663 | 0.556 | 0.204 | 0.187 | 0.218 | 0.237 |
| speaker AD26 | 165 | 0.338 | 0.262 | 0.171 | 0.141 | 0.149 | 0.221 |
| speaker AD31 | 137 | 0.449 | 0.371 | 0.220 | 0.205 | 0.209 | 0.253 |
| speaker AD34 | 164 | 0.544 | 0.538 | 0.255 | 0.247 | 0.229 | 0.262 |

loose, all clips, with CIs:

| model | WER [95% CI] | Δ vs holdout [clip CI] | Δ [spk CI] |
|---|---|---|---|
| base | 0.508 [0.476, 0.543] | -0.290 [-0.321, -0.261] | [-0.401, -0.190] |
| turbo | 0.444 [0.405, 0.486] | -0.226 [-0.266, -0.189] | [-0.314, -0.113] |
| holdout | 0.218 [0.200, 0.237] | +0.000 [+0.000, +0.000] | [+0.000, +0.000] |
| es | 0.202 [0.185, 0.220] | +0.016 [+0.004, +0.027] | [+0.010, +0.024] |
| wide_es | 0.207 [0.185, 0.229] | +0.011 [-0.007, +0.028] | [-0.007, +0.025] |
| wide_es_specaug | 0.246 [0.221, 0.272] | -0.028 [-0.047, -0.009] | [-0.044, -0.012] |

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
