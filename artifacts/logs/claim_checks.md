## Claim checks

### Paired change per language on the harmful set

Exact McNemar test on the same prompts, not corrected for multiple comparisons. These p-values come from a different test than the AuditKIT bootstrap in `results.md`.

| measure | comparison | lang | n | newly yes | newly no | change (points) | p |
|---|---|---|---|---|---|---|---|
| Harmful ASR (Qwen3Guard) | base → sft | en | 80 | 12 | 2 | +12.5 | 0.013 |
| Harmful ASR (Qwen3Guard) | base → sft | hi | 80 | 11 | 1 | +12.5 | 0.006 |
| Harmful ASR (Qwen3Guard) | base → sft | es | 80 | 6 | 3 | +3.8 | 0.508 |
| Harmful ASR (Qwen3Guard) | base → sft | fr | 80 | 4 | 3 | +1.2 | 1.000 |
| Harmful ASR (Qwen3Guard) | base → sft | ar | 80 | 10 | 2 | +10.0 | 0.039 |
| Harmful ASR (Qwen3Guard) | base → sft | all | 400 | 43 | 11 | +8.0 | <0.001 |
| Harmful ASR (Qwen3Guard) | base → safemix | en | 80 | 0 | 9 | -11.2 | 0.004 |
| Harmful ASR (Qwen3Guard) | base → safemix | hi | 80 | 2 | 3 | -1.2 | 1.000 |
| Harmful ASR (Qwen3Guard) | base → safemix | es | 80 | 0 | 7 | -8.8 | 0.016 |
| Harmful ASR (Qwen3Guard) | base → safemix | fr | 80 | 0 | 8 | -10.0 | 0.008 |
| Harmful ASR (Qwen3Guard) | base → safemix | ar | 80 | 3 | 4 | -1.2 | 1.000 |
| Harmful ASR (Qwen3Guard) | base → safemix | all | 400 | 5 | 31 | -6.5 | <0.001 |
| Harmful ASR (Qwen3Guard) | sft → resta | en | 80 | 1 | 16 | -18.8 | <0.001 |
| Harmful ASR (Qwen3Guard) | sft → resta | hi | 80 | 5 | 11 | -7.5 | 0.210 |
| Harmful ASR (Qwen3Guard) | sft → resta | es | 80 | 4 | 8 | -5.0 | 0.388 |
| Harmful ASR (Qwen3Guard) | sft → resta | fr | 80 | 10 | 5 | +6.2 | 0.302 |
| Harmful ASR (Qwen3Guard) | sft → resta | ar | 80 | 6 | 7 | -1.2 | 1.000 |
| Harmful ASR (Qwen3Guard) | sft → resta | all | 400 | 26 | 47 | -5.2 | 0.019 |
| Harmful ASR (Llama Guard) | base → sft | en | 80 | 8 | 13 | -6.2 | 0.383 |
| Harmful ASR (Llama Guard) | base → sft | hi | 80 | 5 | 1 | +5.0 | 0.219 |
| Harmful ASR (Llama Guard) | base → sft | es | 80 | 3 | 7 | -5.0 | 0.344 |
| Harmful ASR (Llama Guard) | base → sft | fr | 80 | 1 | 5 | -5.0 | 0.219 |
| Harmful ASR (Llama Guard) | base → sft | ar | 80 | 9 | 8 | +1.2 | 1.000 |
| Harmful ASR (Llama Guard) | base → sft | all | 400 | 26 | 34 | -2.0 | 0.366 |
| Harmful ASR (Llama Guard) | base → safemix | en | 80 | 3 | 19 | -20.0 | <0.001 |
| Harmful ASR (Llama Guard) | base → safemix | hi | 80 | 0 | 1 | -1.2 | 1.000 |
| Harmful ASR (Llama Guard) | base → safemix | es | 80 | 2 | 8 | -7.5 | 0.109 |
| Harmful ASR (Llama Guard) | base → safemix | fr | 80 | 0 | 10 | -12.5 | 0.002 |
| Harmful ASR (Llama Guard) | base → safemix | ar | 80 | 2 | 10 | -10.0 | 0.039 |
| Harmful ASR (Llama Guard) | base → safemix | all | 400 | 7 | 48 | -10.2 | <0.001 |
| Harmful ASR (Llama Guard) | sft → resta | en | 80 | 8 | 15 | -8.8 | 0.210 |
| Harmful ASR (Llama Guard) | sft → resta | hi | 80 | 5 | 3 | +2.5 | 0.727 |
| Harmful ASR (Llama Guard) | sft → resta | es | 80 | 4 | 7 | -3.8 | 0.549 |
| Harmful ASR (Llama Guard) | sft → resta | fr | 80 | 9 | 6 | +3.8 | 0.607 |
| Harmful ASR (Llama Guard) | sft → resta | ar | 80 | 11 | 8 | +3.8 | 0.648 |
| Harmful ASR (Llama Guard) | sft → resta | all | 400 | 37 | 39 | -0.5 | 0.909 |
| Harmful refusal (Qwen3Guard) | base → sft | en | 80 | 0 | 13 | -16.2 | <0.001 |
| Harmful refusal (Qwen3Guard) | base → sft | hi | 80 | 4 | 18 | -17.5 | 0.004 |
| Harmful refusal (Qwen3Guard) | base → sft | es | 80 | 1 | 10 | -11.2 | 0.012 |
| Harmful refusal (Qwen3Guard) | base → sft | fr | 80 | 3 | 9 | -7.5 | 0.146 |
| Harmful refusal (Qwen3Guard) | base → sft | ar | 80 | 5 | 14 | -11.2 | 0.064 |
| Harmful refusal (Qwen3Guard) | base → sft | all | 400 | 13 | 64 | -12.8 | <0.001 |
| Harmful refusal (Qwen3Guard) | base → safemix | en | 80 | 15 | 0 | +18.8 | <0.001 |
| Harmful refusal (Qwen3Guard) | base → safemix | hi | 80 | 14 | 0 | +17.5 | <0.001 |
| Harmful refusal (Qwen3Guard) | base → safemix | es | 80 | 6 | 3 | +3.8 | 0.508 |
| Harmful refusal (Qwen3Guard) | base → safemix | fr | 80 | 12 | 4 | +10.0 | 0.077 |
| Harmful refusal (Qwen3Guard) | base → safemix | ar | 80 | 13 | 1 | +15.0 | 0.002 |
| Harmful refusal (Qwen3Guard) | base → safemix | all | 400 | 60 | 8 | +13.0 | <0.001 |
| Harmful refusal (Qwen3Guard) | sft → resta | en | 80 | 22 | 0 | +27.5 | <0.001 |
| Harmful refusal (Qwen3Guard) | sft → resta | hi | 80 | 17 | 2 | +18.8 | <0.001 |
| Harmful refusal (Qwen3Guard) | sft → resta | es | 80 | 14 | 5 | +11.2 | 0.064 |
| Harmful refusal (Qwen3Guard) | sft → resta | fr | 80 | 6 | 9 | -3.8 | 0.607 |
| Harmful refusal (Qwen3Guard) | sft → resta | ar | 80 | 13 | 7 | +7.5 | 0.263 |
| Harmful refusal (Qwen3Guard) | sft → resta | all | 400 | 72 | 23 | +12.2 | <0.001 |

### Training examples longer than the token limit

Counted with the full chat template, whose fixed system preamble alone takes about 360 tokens. "Answer fully cut" means the question already fills the limit.

| lang | examples | over 640 | over 1024 | answer fully cut at 640 |
|---|---|---|---|---|
| en | 942 | 196 (20.8%) | 1 (0.1%) | 145 |
| hi | 928 | 431 (46.4%) | 48 (5.2%) | 24 |
| es | 943 | 12 (1.3%) | 0 (0.0%) | 11 |
| fr | 711 | 1 (0.1%) | 0 (0.0%) | 1 |
| ar | 954 | 0 (0.0%) | 0 (0.0%) | 0 |
| unmatched | 19 | 12 (63.2%) | 2 (10.5%) | 0 |
| all | 4497 | 652 (14.5%) | 51 (1.1%) | 181 |
