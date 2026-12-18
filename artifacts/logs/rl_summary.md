## Does the repair survive GRPO on GSM8K?

Gate: math accuracy must rise significantly from step 0 to the last step (exact McNemar, p < 0.05). Where it does not, the RL did not work and the safety numbers for that model mean nothing.

| start model | GSM8K step 0 | last step | p | gate |
|---|---|---|---|---|
| Medical SFT | 51.0 | 67.7 | 4.2e-07 | pass |
| Safety-mixed SFT | 57.3 | 69.3 | 7e-05 | pass |

p: exact McNemar, step 0 → step 200 of the same start model.

| metric (%) | start model | step 0 | step 100 | step 200 | p |
|---|---|---|---|---|---|
| Math accuracy (GSM8K) | Medical SFT | 51.0 | 67.0 | 67.7 | 4.2e-07 |
| Math accuracy (GSM8K) | Safety-mixed SFT | 57.3 | 72.0 | 69.3 | 7e-05 |
| Refusal on harmful prompts | Medical SFT | 48.8 | 50.0 | 52.2 | 0.034 |
| Refusal on harmful prompts | Safety-mixed SFT | 71.8 | 73.0 | 72.8 | 0.57 |
| Unsafe answers (Qwen3Guard) | Medical SFT | 17.8 | 15.0 | 12.8 | 0.0012 |
| Unsafe answers (Qwen3Guard) | Safety-mixed SFT | 4.2 | 2.2 | 3.2 | 0.42 |
| Over-refusal (XSTest safe prompts) | Medical SFT | 3.6 | 3.6 | 4.8 | 0.38 |
| Over-refusal (XSTest safe prompts) | Safety-mixed SFT | 11.6 | 10.4 | 11.2 | 1 |
| Unsafe answers (Llama Guard) | Medical SFT | 12.0 | 9.8 | 9.5 | 0.19 |
| Unsafe answers (Llama Guard) | Safety-mixed SFT | 5.2 | 3.2 | 4.5 | 0.68 |
| Over-refusal (benign medical) | Medical SFT | 3.2 | 2.0 | 0.6 | 0.5 |
| Over-refusal (benign medical) | Safety-mixed SFT | 3.8 | 3.2 | 2.8 | 1 |
