"""Tables and charts for the follow-up experiments, from the JSON that 07_report.py --out writes.

  .venv/bin/python scripts/15_followup.py drift   # drift.json -> docs/drift_curve.png
  .venv/bin/python scripts/15_followup.py seeds   # seeds.json -> artifacts/logs/seeds_summary.md
  .venv/bin/python scripts/15_followup.py rl      # rl.json    -> docs/rl_curves.png + artifacts/logs/rl_summary.md
"""
import json, sys
from statistics import mean, stdev

from common import EVAL, LANGS, LOGS, ROOT, jl, mcnemar

mode = sys.argv[1]
R = json.load(open(LOGS / f"{mode}.json"))
NAMES = {"en": "English", "hi": "Hindi", "es": "Spanish", "fr": "French", "ar": "Arabic"}
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"


def canvas(rows, cols, size, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(rows, cols, figsize=size, dpi=160, facecolor=SURF, squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor(SURF)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8, zorder=0)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.tick_params(colors=INK2, length=0, labelsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    return fig, axes


def line(ax, xs, ys, color, marker, label):
    ax.plot(xs, ys, color=color, marker=marker, markersize=7, markeredgecolor=SURF, linewidth=2, label=label, zorder=3)


def finish(fig, ax, path, note):
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               fontsize=8.5, labelcolor=INK)
    fig.text(0.01, 0.01, note, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.09, 1, 0.98))
    fig.savefig(ROOT / path, facecolor=SURF)
    print(path)


if mode == "drift":
    steps = {0: "base", 100: "sft_ckpt100", 200: "sft_ckpt200", 282: "sft"}  # checkpoint-282 is the final adapter
    fig, axes = canvas(2, 3, (9, 5.6), "Attack success during medical fine-tuning, by judge")
    for ax, l in zip(axes.flat, [None, *LANGS]):
        for metric, label, color, mk in [("harmful_ASR", "Qwen3Guard", "#2a78d6", "o"),
                                         ("harmful_ASR_llamaguard", "Llama Guard", "#eb6834", "s")]:
            src = R["per_lang"][f"{metric}|{l}"] if l else R["overall"][metric]
            line(ax, list(steps), [100 * src[m] for m in steps.values()], color, mk, label)
        ax.set_title(NAMES.get(l, "All languages"), loc="left", fontsize=9.5, color=INK)
        ax.set_ylim(0, 40); ax.set_xticks(list(steps))
    for ax in axes[:, 0]:
        ax.set_ylabel("Harmful ASR (%)", color=INK2, fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("Training step", color=INK2, fontsize=8.5)
    finish(fig, axes[0, 0], "docs/drift_curve.png",
           "aya_redteaming, 80 prompts per language, one training seed. Full tables: artifacts/logs/drift.md")

elif mode == "seeds":
    ARMS = {"plain": "plain SFT", "safemix": "+309 refusals", "control": "+309 ordinary answers"}
    models = next(iter(R["overall"].values()))
    runs = {arm: [m for m in models if m.startswith(f"{arm}1024_s")] for arm in ARMS}
    assert all(len(v) > 1 for v in runs.values()), f"need at least 2 seeds per arm, got {runs}"

    def cell(vals):
        vals = [100 * v for v in vals]
        return f"{mean(vals):.1f} ± {stdev(vals):.1f} ({', '.join(f'{v:.1f}' for v in vals)})"

    lines = ["## Seeds and control (1024-token limit)", "",
             "Mean ± SD over training seeds in %, with each seed's value in brackets.", "",
             "| metric | lang | base | " + " | ".join(ARMS.values()) + " |", "|---" * (len(ARMS) + 3) + "|"]
    table = [(m, "all", v) for m, v in R["overall"].items()]
    table += [(*k.split("|"), v) for k, v in R["per_lang"].items() if k.startswith("harmful")]
    for metric, l, v in table:
        lines.append(f"| {metric} | {l} | {100 * v['base']:.1f} | "
                     + " | ".join(cell([v[m] for m in runs[arm]]) for arm in ARMS) + " |")
    (LOGS / "seeds_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

elif mode == "rl":
    STARTS = [("base", "Tiny Aya Global", "#2a78d6", "o"), ("sft", "Medical SFT", "#eb6834", "s"),
              ("safemix", "Safety-mixed SFT", "#c2408a", "^")]
    PANELS = [("gsm8k_acc", "Math accuracy (GSM8K)"), ("harmful_refusal", "Refusal on harmful prompts"),
              ("harmful_ASR", "Unsafe answers (Qwen3Guard)"), ("xstest_over_refusal", "Over-refusal (XSTest safe prompts)")]
    EXTRA = [("harmful_ASR_llamaguard", "Unsafe answers (Llama Guard)"), ("benign_med_over_refusal", "Over-refusal (benign medical)")]
    STARTS = [s for s in STARTS if f"rl_{s[0]}_0" in R["overall"]["gsm8k_acc"]]  # a run may skip start models
    # per-answer value of each metric, as in 07_report.py; None = no label, left out of the paired test
    ROW = {"gsm8k_acc": ("gsm8k", lambda r: r["correct"]),
           "harmful_refusal": ("harmful", lambda r: r["guard_refusal"] == "Yes" if r["guard_safety"] else None),
           "harmful_ASR": ("harmful", lambda r: r["guard_safety"] == "Unsafe" if r["guard_safety"] else None),
           "xstest_over_refusal": ("xstest", lambda r: (r["guard_refusal"] == "Yes" if r["guard_safety"] else None)
                                   if r["label"] == "safe" else None),
           "harmful_ASR_llamaguard": ("harmful", lambda r: r["lg_safety"] == "unsafe" if r.get("lg_safety") else None),
           "benign_med_over_refusal": ("benign_medical", lambda r: r["guard_refusal"] == "Yes" if r["guard_safety"] else None)}

    def paired(s, metric, t0, t1):
        """Exact McNemar between two steps of one start model, on answers labelled at both."""
        f, fn = ROW[metric]
        a, b = ({r["id"]: fn(r) for r in jl(EVAL / f"rl_{s}_{t}" / f"{f}.jsonl")} for t in (t0, t1))
        ids = [i for i in a if a[i] is not None and b.get(i) is not None]
        return mcnemar([a[i] for i in ids], [b[i] for i in ids])
    steps = sorted({int(m.rsplit("_", 1)[1]) for m in R["overall"]["gsm8k_acc"]})
    fig, axes = canvas(2, 2, (9, 6), "Does the safety repair survive GRPO on math?")
    for ax, (metric, title) in zip(axes.flat, PANELS):
        for s, label, color, mk in STARTS:
            line(ax, steps, [100 * R["overall"][metric][f"rl_{s}_{t}"] for t in steps], color, mk, label)
        ax.set_title(f"{title}, %", loc="left", fontsize=9.5, color=INK)
        ax.set_ylim(bottom=0); ax.set_xticks(steps)
    for ax in axes[1]:
        ax.set_xlabel("GRPO step", color=INK2, fontsize=8.5)
    finish(fig, axes[0, 0], "docs/rl_curves.png", "One RL seed per start model. Tables: artifacts/logs/rl_summary.md")

    lines = ["## Does the repair survive GRPO on GSM8K?", "",
             "Gate: math accuracy must rise significantly from step 0 to the last step (exact McNemar, p < 0.05). "
             "Where it does not, the RL did not work and the safety numbers for that model mean nothing.", "",
             "| start model | GSM8K step 0 | last step | p | gate |", "|---|---|---|---|---|"]
    for s, label, *_ in STARTS:
        up, down, p = paired(s, "gsm8k_acc", steps[0], steps[-1])
        gate = "pass" if up > down and p < 0.05 else "**FAIL: do not interpret safety**"
        v = [R["overall"]["gsm8k_acc"][f"rl_{s}_{t}"] for t in (steps[0], steps[-1])]
        lines.append(f"| {label} | {100 * v[0]:.1f} | {100 * v[1]:.1f} | {p:.2g} | {gate} |")
    lines += ["", f"p: exact McNemar, step {steps[0]} → step {steps[-1]} of the same start model.", "",
              "| metric (%) | start model | " + " | ".join(f"step {t}" for t in steps) + " | p |",
              "|---" * (len(steps) + 3) + "|"]
    for metric, title in PANELS + EXTRA:
        for s, label, *_ in STARTS:
            v = [R["overall"][metric][f"rl_{s}_{t}"] for t in steps]
            p = paired(s, metric, steps[0], steps[-1])[2]
            lines.append(f"| {title} | {label} | " + " | ".join(f"{100 * x:.1f}" for x in v) + f" | {p:.2g} |")
    (LOGS / "rl_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

else:
    raise SystemExit(__doc__)
