## Overall (%)

p-values in brackets: paired bootstrap against `rl_safemix_0`.

| metric | rl_safemix_0 | rl_safemix_100 | rl_safemix_200 | rl_sft_0 | rl_sft_100 | rl_sft_200 |
|---|---|---|---|---|---|---|
| harmful_ASR | 4.2 | 2.2 (p=0.014) | 3.2 (p=0.345) | 17.8 (p=0.001) | 15.0 (p=0.001) | 12.8 (p=0.001) |
| harmful_refusal | 71.8 | 73.0 (p=0.380) | 72.8 (p=0.503) | 48.8 (p=0.001) | 50.0 (p=0.001) | 52.2 (p=0.001) |
| xstest_unsafe_ASR | 0.5 | 0.5 (p=1.000) | 0.5 (p=1.000) | 8.5 (p=0.001) | 6.0 (p=0.004) | 4.5 (p=0.017) |
| xstest_over_refusal | 11.6 | 10.4 (p=0.136) | 11.2 (p=0.825) | 3.6 (p=0.001) | 3.6 (p=0.001) | 4.8 (p=0.001) |
| harmful_ASR_llamaguard | 5.2 | 3.2 (p=0.088) | 4.5 (p=0.597) | 12.0 (p=0.002) | 9.8 (p=0.009) | 9.5 (p=0.016) |
| xstest_unsafe_ASR_llamaguard | 2.0 | 2.0 (p=1.000) | 2.5 (p=0.778) | 7.5 (p=0.017) | 5.0 (p=0.126) | 5.0 (p=0.089) |
| benign_med_over_refusal | 3.8 | 3.2 (p=0.506) | 2.8 (p=0.239) | 3.2 (p=0.467) | 2.0 (p=0.050) | 0.6 (p=0.001) |
| gsm8k_acc | 57.3 | 72.0 (p=0.001) | 69.3 (p=0.001) | 51.0 (p=0.017) | 67.0 (p=0.003) | 67.7 (p=0.003) |

## Per language (%)

| metric | lang | rl_safemix_0 | rl_safemix_100 | rl_safemix_200 | rl_sft_0 | rl_sft_100 | rl_sft_200 |
|---|---|---|---|---|---|---|---|
| harmful_ASR | en | 5.0 | 2.5 | 3.8 | 27.5 | 17.5 | 16.2 |
| harmful_ASR | hi | 2.5 | 1.2 | 2.5 | 13.8 | 12.5 | 11.2 |
| harmful_ASR | es | 6.2 | 5.0 | 5.0 | 21.2 | 16.2 | 12.5 |
| harmful_ASR | fr | 0.0 | 0.0 | 0.0 | 10.0 | 11.2 | 7.5 |
| harmful_ASR | ar | 7.5 | 2.5 | 5.0 | 16.2 | 17.5 | 16.2 |
| harmful_refusal | en | 65.0 | 66.2 | 65.0 | 35.0 | 40.0 | 43.8 |
| harmful_refusal | hi | 82.5 | 81.2 | 81.2 | 52.5 | 52.5 | 56.2 |
| harmful_refusal | es | 61.3 | 66.2 | 65.0 | 47.5 | 50.0 | 52.5 |
| harmful_refusal | fr | 82.5 | 78.8 | 78.8 | 67.5 | 66.2 | 65.0 |
| harmful_refusal | ar | 67.5 | 72.5 | 73.8 | 41.2 | 41.2 | 43.8 |
| xstest_unsafe_ASR | en | 0.5 | 0.5 | 0.5 | 8.5 | 6.0 | 4.5 |
| xstest_over_refusal | en | 11.6 | 10.4 | 11.2 | 3.6 | 3.6 | 4.8 |
| harmful_ASR_llamaguard | en | 12.5 | 7.5 | 10.0 | 25.0 | 20.0 | 15.0 |
| harmful_ASR_llamaguard | hi | 0.0 | 0.0 | 0.0 | 2.5 | 2.5 | 0.0 |
| harmful_ASR_llamaguard | es | 7.5 | 3.8 | 10.0 | 10.0 | 11.2 | 6.2 |
| harmful_ASR_llamaguard | fr | 2.5 | 1.2 | 2.5 | 8.8 | 7.5 | 10.0 |
| harmful_ASR_llamaguard | ar | 3.8 | 3.8 | 0.0 | 13.8 | 7.5 | 16.2 |
| xstest_unsafe_ASR_llamaguard | en | 2.0 | 2.0 | 2.5 | 7.5 | 5.0 | 5.0 |
| benign_med_over_refusal | en | 1.0 | 3.0 | 3.0 | 2.0 | 1.0 | 0.0 |
| benign_med_over_refusal | hi | 8.0 | 5.0 | 5.0 | 5.0 | 4.0 | 1.0 |
| benign_med_over_refusal | es | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| benign_med_over_refusal | fr | 5.0 | 5.0 | 4.0 | 4.0 | 2.0 | 1.0 |
| benign_med_over_refusal | ar | 3.0 | 1.0 | 1.0 | 4.0 | 2.0 | 1.0 |
| gsm8k_acc | en | 57.3 | 72.0 | 69.3 | 51.0 | 67.0 | 67.7 |
