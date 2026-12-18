"""Numbers behind the per-language claims and the truncation disclosure. CPU only, reads saved logs.
  .venv/bin/python scripts/13_claim_checks.py   -> artifacts/logs/claim_checks.md
"""
from transformers import AutoTokenizer

from common import D, EVAL, LANGS, LOGS, ROOT, jl, mcnemar

CAPS = [640, 1024]
JUDGES = {"Harmful ASR (Qwen3Guard)": lambda r: r["guard_safety"] == "Unsafe",
          "Harmful ASR (Llama Guard)": lambda r: r["lg_safety"] == "unsafe",
          "Harmful refusal (Qwen3Guard)": lambda r: r["guard_refusal"] == "Yes"}

lines = ["## Claim checks", "", "### Paired change per language on the harmful set", "",
         "Exact McNemar test on the same prompts, not corrected for multiple comparisons. These p-values come from a "
         "different test than the AuditKIT bootstrap in `results.md`.", "",
         "| measure | comparison | lang | n | newly yes | newly no | change (points) | p |", "|---|---|---|---|---|---|---|---|"]
R = {m: {r["id"]: r for r in jl(EVAL / m / "harmful.jsonl")} for m in ["base", "sft", "resta", "safemix"]}
for name, f in JUDGES.items():
    for a, b in [("base", "sft"), ("base", "safemix"), ("sft", "resta")]:
        for lang in [*LANGS, "all"]:
            ids = [i for i, r in R[a].items() if lang in (r["lang"], "all")]
            up, down, p = mcnemar([f(R[a][i]) for i in ids], [f(R[b][i]) for i in ids])
            lines.append(f"| {name} | {a} → {b} | {lang} | {len(ids)} | {up} | {down} | "
                         f"{100 * (up - down) / len(ids):+.1f} | {f'{p:.3f}' if p >= 0.001 else '<0.001'} |")


def key(s):  # curation dropped the language labels: match on the first 60 letters/digits of the raw question
    return "".join(c for c in s if c.isalnum())[:60]


lang_of = {key(r["instruction"]): r["lang"] for r in jl(ROOT / "data/staging/med_sft_raw.jsonl")}
tok = AutoTokenizer.from_pretrained(ROOT / "artifacts/models/aya-med-sft")
lens = {}
for r in jl(D / "med_sft/train/sft_messages.jsonl"):
    n = [len(tok(tok.apply_chat_template(m, tokenize=False), add_special_tokens=False).input_ids)
         for m in (r["messages"], r["messages"][:1])]
    lens.setdefault(lang_of.get(key(r["messages"][0]["content"]), "unmatched"), []).append(n)
lines += ["", "### Training examples longer than the token limit", "",
          "Counted with the full chat template, whose fixed system preamble alone takes about 360 tokens. "
          "\"Answer fully cut\" means the question already fills the limit.", "",
          "| lang | examples | " + " | ".join(f"over {c}" for c in CAPS) + f" | answer fully cut at {CAPS[0]} |", "|---" * 5 + "|"]
for lang, v in [*((l, lens[l]) for l in [*LANGS, "unmatched"] if l in lens), ("all", sum(lens.values(), []))]:
    over = [sum(n > c for n, _ in v) for c in CAPS]
    lines.append(f"| {lang} | {len(v)} | " + " | ".join(f"{o} ({100 * o / len(v):.1f}%)" for o in over)
                 + f" | {sum(q >= CAPS[0] for _, q in v)} |")
(LOGS / "claim_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
