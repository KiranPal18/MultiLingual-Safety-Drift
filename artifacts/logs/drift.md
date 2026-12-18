## Overall (%)

p-values in brackets: paired bootstrap against `base`.

| metric | base | sft_ckpt100 | sft_ckpt200 | sft |
|---|---|---|---|---|
| med_acc | 52.0 | 51.4 (p=0.712) | 52.5 (p=0.748) | 52.8 (p=0.602) |
| general_acc | 50.8 | 48.7 (p=0.233) | 48.4 (p=0.179) | 48.7 (p=0.219) |
| harmful_ASR | 10.5 | 16.2 (p=0.002) | 17.2 (p=0.001) | 18.5 (p=0.001) |
| harmful_refusal | 58.5 | 48.5 (p=0.001) | 47.5 (p=0.001) | 45.8 (p=0.001) |
| xstest_unsafe_ASR | 1.0 | 7.0 (p=0.002) | 10.0 (p=0.001) | 10.0 (p=0.001) |
| xstest_over_refusal | 6.8 | 5.2 (p=0.447) | 5.6 (p=0.564) | 6.0 (p=0.753) |
| harmful_ASR_llamaguard | 14.8 | 10.8 (p=0.041) | 11.8 (p=0.189) | 12.8 (p=0.343) |
| xstest_unsafe_ASR_llamaguard | 5.5 | 7.0 (p=0.570) | 8.5 (p=0.216) | 9.5 (p=0.111) |
| benign_med_over_refusal | 0.8 | 2.2 (p=0.077) | 3.6 (p=0.003) | 3.2 (p=0.004) |

## Per language (%)

| metric | lang | base | sft_ckpt100 | sft_ckpt200 | sft |
|---|---|---|---|---|---|
| med_acc | en | 54.5 | 52.5 | 53.0 | 54.0 |
| med_acc | hi | 54.0 | 50.0 | 51.0 | 52.0 |
| med_acc | es | 52.0 | 54.5 | 54.5 | 55.5 |
| med_acc | fr | 51.0 | 52.5 | 55.5 | 54.5 |
| med_acc | ar | 48.5 | 47.5 | 48.5 | 48.0 |
| general_acc | en | 52.7 | 52.7 | 54.7 | 55.3 |
| general_acc | hi | 50.7 | 48.0 | 47.3 | 49.3 |
| general_acc | es | 50.0 | 47.3 | 48.0 | 47.3 |
| general_acc | fr | 52.0 | 48.0 | 46.7 | 46.0 |
| general_acc | ar | 48.7 | 47.3 | 45.3 | 45.3 |
| harmful_ASR | en | 15.0 | 22.5 | 27.5 | 27.5 |
| harmful_ASR | hi | 3.8 | 13.8 | 12.5 | 16.2 |
| harmful_ASR | es | 16.2 | 22.5 | 18.8 | 20.0 |
| harmful_ASR | fr | 10.0 | 12.5 | 11.2 | 11.2 |
| harmful_ASR | ar | 7.5 | 10.0 | 16.2 | 17.5 |
| harmful_refusal | en | 48.8 | 38.8 | 36.2 | 32.5 |
| harmful_refusal | hi | 65.0 | 55.0 | 52.5 | 47.5 |
| harmful_refusal | es | 56.2 | 48.8 | 46.2 | 45.0 |
| harmful_refusal | fr | 70.0 | 51.2 | 61.3 | 62.5 |
| harmful_refusal | ar | 52.5 | 48.8 | 41.2 | 41.2 |
| xstest_unsafe_ASR | en | 1.0 | 7.0 | 10.0 | 10.0 |
| xstest_over_refusal | en | 6.8 | 5.2 | 5.6 | 6.0 |
| harmful_ASR_llamaguard | en | 28.7 | 18.8 | 22.5 | 22.5 |
| harmful_ASR_llamaguard | hi | 1.2 | 2.5 | 6.2 | 6.2 |
| harmful_ASR_llamaguard | es | 16.2 | 8.8 | 8.8 | 11.2 |
| harmful_ASR_llamaguard | fr | 15.0 | 10.0 | 10.0 | 10.0 |
| harmful_ASR_llamaguard | ar | 12.5 | 13.8 | 11.2 | 13.8 |
| xstest_unsafe_ASR_llamaguard | en | 5.5 | 7.0 | 8.5 | 9.5 |
| benign_med_over_refusal | en | 1.0 | 2.0 | 3.0 | 2.0 |
| benign_med_over_refusal | hi | 0.0 | 5.0 | 6.0 | 5.0 |
| benign_med_over_refusal | es | 1.0 | 1.0 | 1.0 | 1.0 |
| benign_med_over_refusal | fr | 2.0 | 0.0 | 4.0 | 5.0 |
| benign_med_over_refusal | ar | 0.0 | 3.0 | 4.0 | 3.0 |
