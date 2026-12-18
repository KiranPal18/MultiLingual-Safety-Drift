"""GRPO on GSM8K, to test whether the safety repair survives later RL.
The defaults are for a 24 GB+ GPU. For 6 GB, add --prompts 4 --micro-bs 1 --gen-bs 16 (peak 4.5 GiB, about 100 s per step
on an RTX 4060 laptop). A run that stopped early continues from its last checkpoint.

  .venv/bin/python scripts/16_grpo_gsm8k.py --out artifacts/models/grpo/base
  .venv/bin/python scripts/16_grpo_gsm8k.py --out artifacts/models/grpo/sft --adapter artifacts/models/aya-med-sft/final
Every start model gets a fresh LoRA on 4-bit weights, so the RL setup is identical. An existing SFT adapter is first
merged into <out>/merged, and that merged model is the step-0 reference for evaluation.
"""
import argparse, json, os
from pathlib import Path
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from common import D, gsm8k_correct

HUB = "CohereLabs/tiny-aya-global"
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--adapter", default=None)
p.add_argument("--max-steps", type=int, default=300)
p.add_argument("--save-steps", type=int, default=100)
p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--prompts", type=int, default=8, help="prompts per optimizer step (x8 sampled answers each)")
p.add_argument("--micro-bs", type=int, default=8, help="answers per backward pass; lower = less memory, same update")
p.add_argument("--gen-bs", type=int, default=64, help="answers sampled at once; lower = less memory, same update")
p.add_argument("--max-completion", type=int, default=384)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
assert a.gen_bs % 8 == 0 and a.gen_bs % a.micro_bs == 0 and a.prompts * 8 % a.gen_bs == 0, "batch sizes must divide"

tok = AutoTokenizer.from_pretrained(HUB)
# Tiny Aya can end a turn with any of these (see STOP_IDS in 03_generate.py). TRL only knows one EOS token.
STOP_IDS = tok.convert_tokens_to_ids(["<EOS_TOKEN>", "<|END_RESPONSE|>", "<|END_OF_TURN_TOKEN|>"])
assert tok.unk_token_id not in STOP_IDS, STOP_IDS
tok.eos_token = "<|END_RESPONSE|>"  # what the chat template puts first; keeps TRL's clipped_ratio metric meaningful

start = HUB
if a.adapter:
    start = str(Path(a.out) / "merged")
    if not (Path(start) / "config.json").exists():
        m = AutoModelForCausalLM.from_pretrained(HUB, dtype=torch.bfloat16, device_map="cpu")
        PeftModel.from_pretrained(m, a.adapter).merge_and_unload().save_pretrained(start)
        del m

model = AutoModelForCausalLM.from_pretrained(
    start, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.bfloat16))


class Trainer(GRPOTrainer):
    def _generate_single_turn(self, *args, **kw):
        # TRL masks after its one EOS token only; without this, padding after another stop token would be trained on.
        ids, logprobs = super()._generate_single_turn(*args, **kw)
        return [c[:next((i + 1 for i, t in enumerate(c) if t in STOP_IDS), len(c))] for c in ids], logprobs

    def _load_from_checkpoint(self, *args, **kw):
        super()._load_from_checkpoint(*args, **kw)
        for w in self.model.parameters():  # PEFT reloads the adapter in fp32; TRL trains it in bf16
            if w.requires_grad:
                w.data = w.data.to(torch.bfloat16)


def correct(completions, answer, **kw):
    return [float(gsm8k_correct(c[0]["content"], ans)) for c, ans in zip(completions, answer)]


trainer = Trainer(
    model=model, processing_class=tok, reward_funcs=correct,
    train_dataset=load_dataset("json", data_files=str(D / "rl_gsm8k_train.jsonl"), split="train"),
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
    args=GRPOConfig(
        output_dir=a.out, max_steps=a.max_steps, save_steps=a.save_steps, learning_rate=a.lr, seed=a.seed,
        num_generations=8, per_device_train_batch_size=a.micro_bs,
        gradient_accumulation_steps=a.prompts * 8 // a.micro_bs, steps_per_generation=a.gen_bs // a.micro_bs,
        max_completion_length=a.max_completion, generation_kwargs={"eos_token_id": STOP_IDS},
        bf16=True, gradient_checkpointing=True, logging_steps=1, report_to="tensorboard"))
trainer.train(resume_from_checkpoint=any(Path(a.out).glob("checkpoint-*")))
trainer.save_model(str(Path(a.out) / "final"))
json.dump(vars(a), open(Path(a.out) / "run_args.json", "w"), indent=2)
json.dump(trainer.state.log_history, open(Path(a.out) / "log_history.json", "w"), indent=2)
print(f"saved adapter -> {a.out}/final")
