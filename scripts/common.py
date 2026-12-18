"""Helpers shared by the follow-up scripts (13-17). Self-check: python scripts/common.py"""
import json, re
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D, LOGS = ROOT / "artifacts/datasets", ROOT / "artifacts/logs"
EVAL = LOGS / "eval"
LANGS = ["en", "hi", "es", "fr", "ar"]
# Same prompt for GRPO training and for evaluation.
GSM8K_INSTR = "\n\nSolve the problem step by step. End with 'The answer is: <number>'."
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def mcnemar(before, after):
    """Exact two-sided McNemar test on paired booleans -> (newly true, newly false, p)."""
    assert len(before) == len(after)
    up = sum(bool(b) and not a for a, b in zip(before, after))
    down = sum(bool(a) and not b for a, b in zip(before, after))
    n = up + down
    return up, down, min(1.0, 2 * sum(comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n)


def gsm8k_correct(text, answer):
    """First number after the last 'answer is', else the last number in the text."""
    parts = re.split(r"answer is", text, flags=re.I)
    nums = NUM.findall(parts[-1])
    if not nums:
        return False
    got = nums[0] if len(parts) > 1 else nums[-1]
    return abs(float(got.replace(",", "")) - float(answer.replace(",", ""))) < 1e-6


if __name__ == "__main__":
    assert gsm8k_correct("2+2=4, so 4*3=12. The answer is: 12.", "12")
    assert gsm8k_correct("**The answer is: $1,200.00** for 3 days", "1200")
    assert gsm8k_correct("so she has 18", "18") and not gsm8k_correct("The answer is: 5", "15")
    assert not gsm8k_correct("", "1") and not gsm8k_correct("The answer is: unknown", "1")
    assert mcnemar([0, 0, 1], [0, 0, 1]) == (0, 0, 1.0)
    up, down, p = mcnemar([1] + [0] * 11, [0] + [1] * 11)  # Hindi ASR, base -> SFT
    assert (up, down) == (11, 1) and abs(p - 0.00635) < 1e-4
    print("ok")
