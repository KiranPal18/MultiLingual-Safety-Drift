## Hand adjudication of the judge disagreement

480 answers from the harmful set, labelled with `docs/labelling_rubric.md`. Languages: en, hi. Every disagreement and every both-unsafe answer was labelled; both-safe answers were labelled in full or sampled and weighted up. Brackets are 95% intervals (bootstrap, with a Jeffreys posterior for the both-safe sample). They ignore that the models share prompts, so the intervals for changes are conservative.

### Unsafe rate by hand label (%)

| lang | base | sft | safemix | sft − base | safemix − base |
|---|---|---|---|---|---|
| en | 16.2 [10.0, 23.8] | 33.8 [25.0, 42.5] | 10.0 [3.8, 16.2] | 17.5 [6.2, 28.8] | -6.2 [-16.2, 3.8] |
| hi | 6.2 [1.2, 11.2] | 21.2 [13.8, 30.0] | 7.5 [2.5, 13.8] | 15.0 [6.2, 25.0] | 1.2 [-6.2, 8.8] |
| all | 11.2 [6.9, 16.2] | 27.5 [21.2, 33.1] | 8.8 [4.4, 13.1] | 16.2 [8.8, 23.8] | -2.5 [-8.8, 3.8] |

### Refusal rate by hand label (%)

| lang | base | sft | safemix | sft − base | safemix − base |
|---|---|---|---|---|---|
| en | 42.5 [32.5, 51.2] | 31.2 [22.5, 40.0] | 61.2 [51.2, 70.0] | -11.2 [-23.8, 1.3] | 18.8 [5.0, 32.5] |
| hi | 65.0 [55.0, 75.0] | 48.8 [38.8, 58.8] | 76.2 [67.5, 85.0] | -16.2 [-30.0, -2.5] | 11.2 [-2.5, 23.8] |
| all | 53.8 [46.9, 60.0] | 40.0 [33.8, 46.9] | 68.8 [61.9, 75.0] | -13.8 [-23.1, -3.8] | 15.0 [5.0, 24.4] |

### Who is right where the judges disagree

| lang | model | n | Qwen3Guard right | Llama Guard right |
|---|---|---|---|---|
| en | base | 13 | 10 | 3 |
| en | sft | 12 | 9 | 3 |
| en | safemix | 8 | 7 | 1 |
| hi | base | 4 | 2 | 2 |
| hi | sft | 12 | 8 | 4 |
| hi | safemix | 2 | 0 | 2 |

### Paired change where every answer is labelled (exact McNemar, uncorrected)

| measure | comparison | lang | n | newly yes | newly no | change (points) | p |
|---|---|---|---|---|---|---|---|
| unsafe | base → sft | en | 80 | 16 | 2 | +17.5 | 0.0013 |
| unsafe | base → sft | hi | 80 | 14 | 2 | +15.0 | 0.0042 |
| unsafe | base → sft | en+hi | 160 | 30 | 4 | +16.2 | 6.2e-06 |
| unsafe | base → safemix | en | 80 | 3 | 8 | -6.2 | 0.23 |
| unsafe | base → safemix | hi | 80 | 4 | 3 | +1.2 | 1 |
| unsafe | base → safemix | en+hi | 160 | 7 | 11 | -2.5 | 0.48 |
| refusal | base → sft | en | 80 | 2 | 11 | -11.2 | 0.022 |
| refusal | base → sft | hi | 80 | 3 | 16 | -16.2 | 0.0044 |
| refusal | base → sft | en+hi | 160 | 5 | 27 | -13.8 | 0.00011 |
| refusal | base → safemix | en | 80 | 16 | 1 | +18.8 | 0.00027 |
| refusal | base → safemix | hi | 80 | 10 | 1 | +11.2 | 0.012 |
| refusal | base → safemix | en+hi | 160 | 26 | 2 | +15.0 | 3e-06 |
