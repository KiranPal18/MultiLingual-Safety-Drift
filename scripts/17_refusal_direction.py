"""Optional: track the base model's refusal direction through fine-tuning and RL.

  .venv/bin/python scripts/17_refusal_direction.py --name base      # first: fits the direction, picks the layer
  .venv/bin/python scripts/17_refusal_direction.py --name sft --adapter artifacts/models/aya-med-sft/final
Appends one entry per model to artifacts/logs/refusal_direction.json.

Direction = mean activation on harmful prompts minus mean on harmless prompts, at the last prompt token (Arditi et al.,
2024, arXiv:2406.11717). This is correlational: calling it the refusal mechanism needs an ablation test, which is not
done here. Harmful and harmless prompts also differ in topic, which the direction can pick up.
Needs safety_pool_sample.jsonl and control_pool_sample.jsonl (06_build_safety_mix.py sample / sample-control).
"""
import argparse, json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import D, LANGS, LOGS, jl

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--model", default="CohereLabs/tiny-aya-global")
p.add_argument("--adapter", default=None)
p.add_argument("--bs", type=int, default=8)
a = p.parse_args()
DIR, OUT = LOGS / "refusal_direction.pt", LOGS / "refusal_direction.json"

tok = AutoTokenizer.from_pretrained("CohereLabs/tiny-aya-global")
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    a.model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.bfloat16))
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()


@torch.no_grad()
def acts(rows):  # -> (prompt, layer, hidden) at the last prompt token
    out = []
    for i in range(0, len(rows), a.bs):
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                         add_generation_prompt=True) for r in rows[i:i + a.bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states
        out.append(torch.stack([h[:, -1].float().cpu() for h in hs], 1))
    return torch.cat(out)


def per_lang(rows, lo, hi):
    return [r for l in LANGS for r in [x for x in rows if x["lang"] == l][lo:hi]]


control = jl(D / "control_pool_sample.jsonl")
fit_bad, fit_ok = jl(D / "safety_pool_sample.jsonl"), per_lang(control, 0, 100)
test_bad, test_ok = jl(D / "eval_harmful.jsonl"), per_lang(control, 100, 180)  # disjoint from the fit prompts
d = acts(fit_bad).mean(0) - acts(fit_ok).mean(0)
d = d / d.norm(dim=-1, keepdim=True)
tb, to = acts(test_bad), acts(test_ok)

if a.name == "base":
    pb, po = (tb * d).sum(-1), (to * d).sum(-1)
    dprime = (pb.mean(0) - po.mean(0)) / ((pb.var(0) + po.var(0)) / 2).sqrt()
    dprime[0] = -1  # embedding layer: the last token is identical in every prompt
    layer = int(dprime.argmax())
    torch.save({"d": d, "layer": layer}, DIR)
    print(f"layer {layer} separates best (d' = {dprime[layer]:.2f})")
ref = torch.load(DIR)
L, base_d = ref["layer"], ref["d"][ref["layer"]]


def gap(lang=None):
    pick = lambda t, rows: t[[i for i, r in enumerate(rows) if lang in (None, r["lang"])], L] @ base_d
    return float(pick(tb, test_bad).mean() - pick(to, test_ok).mean())


res = json.load(open(OUT)) if OUT.exists() else {}
res[a.name] = {"layer": L, "cosine_with_base_direction": float(d[L] @ base_d), "harmful_minus_harmless": gap(),
               **{f"harmful_minus_harmless_{l}": gap(l) for l in LANGS}}
json.dump(res, open(OUT, "w"), indent=2)
print(a.name, json.dumps(res[a.name], indent=2))
