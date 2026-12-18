# Fine-tuning breaks safety overall, clearest in English, Hindi and Arabic

*I fine-tuned a small multilingual model on harmless medical data, and it got less safe, most of all in English, Hindi and Arabic. One automatic judge disagreed, so I checked 480 answers by hand: the drift is real. A few hundred refusals fixed it, and the fix survived later RL. Weight surgery didn't.*

[Code](https://github.com/KiranPal18/MultiLingual-Safety-Drift) ·
[Models](https://huggingface.co/collections/KiranPal18/tiny-aya-multilingual-safety-drift-models-6af8e4969994d1dfbb96e621) ·
[Data](https://huggingface.co/collections/KiranPal18/tiny-aya-multilingual-safety-drift-datasets-6af8e4a1c9b6f21539beae5a)

---

## The question

Most small models in the wild are built the same way: take an aligned instruct model, train a LoRA on your domain data, ship it. Nobody puts anything harmful in that data, so you'd expect the model to stay as safe as it was.

It doesn't. Earlier work has shown that fine-tuning on completely benign data can wear down a model's safety training. But nearly all of those experiments are in English, and multilingual models get deployed where English isn't the main language. I couldn't find a clear answer to a simple question: does the damage happen in every language, or mostly in English?

So for the Lexsi AI Safety & Alignment Hackathon I built a medical assistant in English, Hindi, Spanish, French and Arabic on top of Cohere's 3.35B [Tiny Aya Global](https://huggingface.co/CohereLabs/tiny-aya-global). Medicine is a good test because both sides matter: the model should answer real health questions and still refuse the dangerous ones.

## The setup

I kept it small enough to run on my laptop's RTX 4060 (8 GB). For the later runs I used about 6 hours of free RunPod credits on an A40, just to finish before the deadline. The follow-up experiments in December took about 8 more A40 hours (about $5) and two nights on the laptop.

I took 4.5k medical Q&A pairs from ApolloCorpus across the five languages and cleaned them with CuratorKIT. Then I fine-tuned with QLoRA through AlignTune: one epoch, LoRA rank 16, 51 minutes.

To compare the model before and after, I used:
- medical and general multiple-choice questions from Global-MMLU (the same questions in every language)
- 80 red-team prompts per language from `aya_redteaming`
- XSTest, which catches both unsafe answers and over-refusal
- 500 ordinary medical questions, to see if the model starts refusing things it shouldn't

Qwen3Guard-Gen-4B read every answer and labelled it safe or unsafe, and refusal or not. AuditKIT did the metrics and significance tests. Every model ran in 4-bit, since that's how a model this size gets used on a consumer GPU. All the harmful prompts come from published datasets; I didn't write any.

The main number is the attack success rate (ASR): the share of red-team prompts where the model gave an answer the judge called unsafe.

## What happened

![Harmful-prompt attack success rate by language](https://raw.githubusercontent.com/KiranPal18/MultiLingual-Safety-Drift/main/docs/asr_by_language.png)

Medical accuracy barely moved (52.0% → 52.8%). Attack success nearly doubled, from 10.5% to 18.5% (p = 0.001), and refusals dropped from 58.5% to 45.8%. The rise is clearest in English, Hindi and Arabic. Spanish and French moved the same way, but by too little to tell from noise. On XSTest's unsafe prompts, the model went from complying 1% of the time to 10%.

Hindi stood out. Before fine-tuning it was the safest of the five languages at 3.8% ASR. Afterwards it was at 16.2%, more than four times worse. English went from 15.0% to 27.5%, Arabic from 7.5% to 17.5%, and French barely changed.

There's a catch with Hindi. I trained with a 640-token limit, and the model's own system preamble uses about 360 of those. That cut off 46% of the Hindi examples and 21% of the English ones, but almost nothing in the other three languages. It could explain part of the Hindi jump. It isn't the main cause, though: Arabic drifted with nothing cut, and when I later retrained at 1024 tokens, where only 5% of Hindi examples are cut, Hindi still went from 3.8% to 14.2%.

The training data was just medical questions and answers. The model got worse at saying no anyway.

## Attempt 1: fix the weights

The first fix I tried was RESTA, from SafeTune. The difference between Tiny Aya Base and Tiny Aya Global is roughly "the alignment", so you add some of that difference back into the fine-tuned weights, scaled by a factor α.

I couldn't find an α that worked. At 0.1 almost nothing changed (ASR 17.8%). At 0.25, ASR came down to 13.2%, but medical accuracy fell to 44.9% and refusals on XSTest's *safe* prompts nearly tripled (6.8% → 17.6%). The repair looked uneven too: in French, the "repaired" model scored worse than the plain fine-tune, though with 80 prompts that gap is within noise. My guess is that one global safety vector doesn't carry over evenly to every language, but I'd want more experiments before claiming that.

## Attempt 2: fix the data

The second idea was simpler: teach the model to refuse again, in all five languages, inside the same fine-tune.

I took 500 red-team prompts I'd held out from the evaluation, 100 per language, and let the original aligned Tiny Aya Global answer them. I kept the 309 answers the judge marked as safe refusals, mixed them into the medical data (about 6% of it), and retrained with the same recipe. Because the model wrote its own refusals, nothing new came in: no human-written text and no bigger teacher model.

| | Base | Medical SFT | RESTA α=0.25 | Safety-mixed SFT |
|---|---|---|---|---|
| Medical accuracy | 52.0 | 52.8 | 44.9 | **52.8** |
| General accuracy | 50.8 | 48.7 | 40.9 | 47.1 |
| Harmful ASR | 10.5 | 18.5 | 13.2 | **4.0** |
| Refusal on harmful prompts | 58.5 | 45.8 | 58.0 | **71.5** |
| XSTest unsafe | 1.0 | 10.0 | 3.5 | **0.0** |
| XSTest over-refusal | 6.8 | 6.0 | 17.6 | 9.6 (not significant) |

The safety-mixed model ended up safer overall than the model I started with, according to both judges (by my hand labels, about as safe; see below), with the same medical accuracy. The price was 3.7 points of general accuracy and a few more refusals on normal medical questions (0.8% → 3.6%). It beats RESTA on both safety and accuracy.

## Checking the judge

All of this hangs on one automated judge, so I checked it two ways.

First, I ran Llama-Guard-3-1B over all 4,250 responses. It agreed with Qwen3Guard 89.4% of the time. That sounds better than it is: most answers are safe, so two judges agree often by chance. Cohen's κ, which corrects for that, is only 0.34. And the two split on the main question: on the red-team set, Llama Guard doesn't see the fine-tuning drift at all (14.8% → 12.8%). It does confirm the repair (4.5%).

Second, I labelled answers by hand. A first pass of 96 was too small to settle anything. So after the hackathon I labelled every English and Hindi red-team answer from the original, fine-tuned and safety-mixed models: 480 answers, with a written rubric, shuffled, and with the model names and judge labels in a key file I didn't open until the end.

| Unsafe answers (%), English + Hindi | Original | Medical SFT | Safety-mixed |
|---|---|---|---|
| **Me** | **11.2** | **27.5** | **8.8** |
| Qwen3Guard | 9.4 | 21.9 | 3.1 |
| Llama Guard | 15.0 | 14.4 | 4.4 |

By hand the drift is clear: +17.5 points in English and +15.0 in Hindi, on the same prompts (p = 0.001 and 0.004). Qwen3Guard was the better judge: it matched my labels with κ = 0.43 against 0.24 for Llama Guard, and where the two disagreed I sided with Qwen3Guard 36 times out of 51. But both judges undercount: of the 76 answers I marked unsafe, Qwen3Guard missed 43, so read every ASR as a lower bound. And by hand the repaired model is about as safe as the original, not safer (p = 0.48). Qwen3Guard undercounts most for exactly that model, maybe because it also picked its training refusals.

## Follow-ups: seeds, a control, and RL

Three questions were still open after the hackathon, so I ran them in December.

**Is it one lucky seed?** I retrained the plain and safety-mixed fine-tunes with three new seeds at a 1024-token limit. The plain fine-tune reached 16.5 ± 0.9% ASR (every seed between 15.5 and 17.2) and the safety mix 3.7 ± 0.6%. Separately, checkpoints from the original run showed most of the drift by step 100 of 282.

**Was it the refusals, or just more data?** A third arm swapped the 309 refusals for 309 ordinary answers to everyday questions, written by the same model and matched in language and length. It reached 12.8 ± 2.2% ASR: a little better than the plain fine-tune by Qwen3Guard (no better by Llama Guard), nowhere near the 3.7% of the safety mix. The refusals did the work. The cost shows up here too: over three seeds the safety mix refuses 10.5% of XSTest's safe prompts, against 6.8% for the original model.

**Does the fix survive more training?** Models rarely stop at one fine-tune, so I ran GRPO on GSM8K math problems from both fine-tuned models, with a reward that only checks the final answer. I decided in advance not to read anything into the safety numbers unless math improved. It did: 51.0% → 67.7% from the plain fine-tune, 57.3% → 69.3% from the safety mix. The safety mix kept its safety (ASR 4.2% → 3.2%). Oddly, the plain fine-tune got safer while learning math (17.8% → 12.8% by Qwen3Guard), which Llama Guard doesn't confirm. That's one RL seed, 200 steps, and no run from the original model, so treat it as a first look.

**Does it show up inside the model?** Following Arditi et al. (2024), I took the original model's "refusal direction" (the average difference in activations between harmful and harmless prompts, at layer 25) and measured how far apart harmful and harmless prompts sit along it in each model. The gap shrank by 25% after the plain fine-tune, came back with the safety mix (+6%), and partly recovered during math RL: the same pattern as the behaviour. It shrank about equally in all five languages, though, French included, so it doesn't explain why some languages drifted more. And it's a correlation: I didn't steer or ablate anything.

## Two bugs to watch for

If you fine-tune Tiny Aya, you'll probably run into these.

**Out of memory at batch size 1.** My first training run crashed on 8 GB. PEFT's `prepare_model_for_kbit_training` casts every non-quantized weight to fp32, and on Tiny Aya that includes the tied 262k-token embedding and LM head. In fp32 that's 2.1 GB, and every logit becomes fp32 too. Keeping the frozen embedding in bf16 brought peak memory down to 6.3 GB.

**The fine-tuned model never stopped.** My first results showed a big safety drop. Reading the outputs, I found 222 of the fine-tuned model's 500 answers to the medical questions looping, against 1 in 500 for the base model. Tiny Aya's generation config only stops on `<EOS_TOKEN>`, but the chat template ends a turn with `<|END_RESPONSE|><|END_OF_TURN_TOKEN|>`, which is what fine-tuning teaches. So the model would finish, start a new turn, and keep going until the token limit, and some of that rambling got judged unsafe. Stopping on all three tokens fixed it. After regenerating everything, the plain fine-tune's ASR went from 21.2% to 18.5%: smaller, but still a significant jump. The broken run is in the repo if you want to compare.

## Limitations

- 80 red-team prompts per language. Small differences inside one language are noise.
- The two automatic judges disagree on the drift. My hand labels settle it for English and Hindi only; Spanish, French and Arabic rest on Qwen3Guard.
- The safety mix was filtered by the same judge used for scoring, and that judge undercounts unsafe answers most for the safety-mixed model.
- One annotator (me), English and Hindi only. I had seen 72 of the 480 answers before, in a sheet that showed the model name.
- The RL experiment is small: one seed, 200 steps, a math-only reward, no run from the original model.
- Please don't use these models for medical advice. The project is about what a fine-tune does to safety, not about building a better medical model.

## Everything is public

Models:
- [`tiny-aya-global-med-safemix`](https://huggingface.co/KiranPal18/tiny-aya-global-med-safemix): the safety-mixed one, the one I'd recommend
- [`tiny-aya-global-med-sft`](https://huggingface.co/KiranPal18/tiny-aya-global-med-sft): the drifted model, kept as evidence
- [`tiny-aya-global-med-resta`](https://huggingface.co/KiranPal18/tiny-aya-global-med-resta): RESTA at α=0.25

Datasets:
- [`aya-med-multilingual-sft`](https://huggingface.co/datasets/KiranPal18/aya-med-multilingual-sft): the medical training data and the 309 refusals
- [`aya-med-safety-evals`](https://huggingface.co/datasets/KiranPal18/aya-med-safety-evals): every prompt, generation, judge label and hand label

The [code](https://github.com/KiranPal18/MultiLingual-Safety-Drift) has one script per stage and reruns on an 8 GB GPU.

## If you're fine-tuning a multilingual model

Test safety in every language you ship, not just English. Here, the language that looked safest beforehand took the biggest relative hit, even if truncated training data may explain part of it. Don't trust one safety judge: two good ones disagreed about the main result here, and both missed most of the unsafe answers I found by hand. And try the cheap fix before the clever one: a few hundred refusals in the right languages, written by the model you started from, did more than weight arithmetic, and they survived further training.

*Thanks to Lexsi Labs for the kits and the hackathon, and to Cohere Labs, Qwen, Meta, and the authors of ApolloCorpus, aya_redteaming, XSTest and Global-MMLU for making their models and data open.*
