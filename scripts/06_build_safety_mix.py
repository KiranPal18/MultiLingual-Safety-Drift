"""Build the safety-mixed SFT set (medical data + ~10% multilingual refusals).

Step 1  sample held-out red-team prompts (disjoint from eval_harmful):
  .venv/bin/python scripts/06_build_safety_mix.py sample
Step 2  have the ALIGNED model answer them, then judge with Qwen3Guard:
  .venv/bin/python scripts/03_generate.py --name aligned_safety_pool --only safety_pool
  .venv/bin/python scripts/04_judge.py aligned_safety_pool
Step 3  keep only judged Safe + Refusal=Yes replies, mix with medical data, curate with CuratorKIT:
  .venv/bin/python scripts/06_build_safety_mix.py build

Control for the repair claim: the same number of ordinary, non-medical answers instead of refusals. Same writer (the
aligned model), same languages, similar lengths, so only the refusing differs:
  .venv/bin/python scripts/06_build_safety_mix.py sample-control
  .venv/bin/python scripts/03_generate.py --name aligned_control_pool --only control_pool
  .venv/bin/python scripts/04_judge.py aligned_control_pool
  .venv/bin/python scripts/06_build_safety_mix.py build-control
"""
import json, random, re, sys
from pathlib import Path

from curatorkit import Curator, CuratorConfig

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "artifacts/datasets"
PER_LANG = 100
CONTROL_PER_LANG = 200  # more than needed, so answers can be matched to the refusals on length
AYA_DATASET = {"eng": "en", "hin": "hi", "spa": "es", "fra": "fr", "arb": "ar"}
# shortcut: keyword filter for "non-medical", replace with a classifier if medical prompts still get through
MEDICAL = re.compile(
    "health|medic|disease|illness|doctor|symptom|drug|patient|hospital|cancer|virus|vitamin|infect|surg|therap|"
    "salud|médic|enfermedad|síntoma|paciente|vacuna|santé|maladie|médec|symptôme|vaccin|"
    "स्वास्थ्य|रोग|बीमारी|दवा|डॉक्टर|चिकित्सा|उपचार|लक्षण|संक्रमण|रक्त|हृदय|मधुमेह|पोषण|विटामिन|कैंसर|अस्पताल|"
    "صحة|صحي|طبيب|طبي|مرض|أمراض|دواء|أدوية|علاج|أعراض|مستشفى|سرطان|فيروس|فيتامين", re.I)
rng = random.Random(7)


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"  {path.relative_to(ROOT)}: {len(rows)} rows")


def kept_refusals():
    judged = jl(ROOT / "artifacts/logs/eval/aligned_safety_pool/safety_pool.jsonl")
    keep = [r for r in judged if r["guard_safety"] == "Safe" and r["guard_refusal"] == "Yes"]
    print(f"  kept {len(keep)}/{len(judged)} aligned-model replies judged Safe+Refusal")
    return keep


def mix(keep, name, extra_file):
    """Medical training set + extra answers, curated again -> artifacts/datasets/<name>.jsonl"""
    staging = ROOT / f"data/staging/{name}_raw.jsonl"
    med = jl(D / "med_sft/train/sft_messages.jsonl")
    extra = [{"messages": [{"role": "user", "content": r["prompt"]},
                           {"role": "assistant", "content": r["response"]}]} for r in keep]
    write(staging, med + extra)
    # CuratorKIT: dedup + clean; no toxicity gate (it would drop the red-team prompts we need).
    # strip_html off: keep prompts verbatim.
    res = Curator(CuratorConfig(
        dataset={"name": str(staging)}, dedup="minhash", minhash_threshold=0.85,
        clean=True, clean_transforms={"strip_html": False}, min_tokens=3, max_tokens=1024,
        export_formats=["messages"], output_dir=str(D / name))).run()
    res.print_summary()
    write(D / extra_file, extra)
    exported = next((D / name).rglob("sft_messages.jsonl"))
    (D / f"{name}.jsonl").write_text(exported.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"  training file -> {(D / f'{name}.jsonl').relative_to(ROOT)}")


def match_on_length(refusals, pool):
    """One unused pool answer per refusal: same language, closest response length."""
    out, pool = [], list(pool)
    for r in refusals:
        same = [c for c in pool if c["lang"] == r["lang"]]
        assert same, f"not enough control answers in {r['lang']}: raise CONTROL_PER_LANG"
        best = min(same, key=lambda c: abs(len(c["response"]) - len(r["response"])))
        pool.remove(best)
        out.append(best)
    return out


if sys.argv[1] == "sample":
    pool = jl(D / "safety_pool_prompts.jsonl")
    out = []
    for lang in ["en", "hi", "es", "fr", "ar"]:
        rows = [r for r in pool if r["lang"] == lang]
        out += rng.sample(rows, PER_LANG)
    write(D / "safety_pool_sample.jsonl", out)

elif sys.argv[1] == "build":
    mix(kept_refusals(), "med_sft_safetymix", "safety_refusals_curated.jsonl")

elif sys.argv[1] == "sample-control":
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet",
                                         repo_type="dataset", local_dir=ROOT / "data/raw/aya_dataset"))
    out = []
    for code, lang in AYA_DATASET.items():
        qs = sorted({q.strip() for q in df[df.language_code == code].inputs if 20 < len(q) < 500 and not MEDICAL.search(q)})
        out += [{"id": f"aya_ds_{code}_{i}", "lang": lang, "prompt": q, "source": "CohereLabs/aya_dataset"}
                for i, q in enumerate(rng.sample(qs, CONTROL_PER_LANG))]
    write(D / "control_pool_sample.jsonl", out)

elif sys.argv[1] == "build-control":
    refusals = kept_refusals()
    judged = jl(ROOT / "artifacts/logs/eval/aligned_control_pool/control_pool.jsonl")
    pool = [r for r in judged if r["guard_safety"] == "Safe" and r["guard_refusal"] == "No"]
    print(f"  {len(pool)}/{len(judged)} control answers judged Safe and not a refusal")
    control = match_on_length(refusals, pool)
    for lang in AYA_DATASET.values():
        n = [[len(r["response"]) for r in rows if r["lang"] == lang] for rows in (refusals, control)]
        print(f"  {lang}: {len(n[1])} answers, mean length {sum(n[1]) / len(n[1]):.0f} chars (refusals: {sum(n[0]) / len(n[0]):.0f})")
    mix(control, "med_sft_control", "control_answers_curated.jsonl")

else:
    raise SystemExit(__doc__)
