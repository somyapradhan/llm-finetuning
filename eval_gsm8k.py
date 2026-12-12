"""Baseline GSM8K evaluation with MLX: fixed prompt, greedy decoding,
strict and lenient answer extraction.

Setup:
    pip install mlx-lm datasets

Usage:
    python eval_gsm8k.py --limit 20                      # smoke test
    python eval_gsm8k.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/base_0p5b
    python eval_gsm8k.py --model path/to/fused_model --out runs/grpo_seed0

Use the SAME prompt, max_tokens and decoding for every model you compare.
Greedy decoding is mlx_lm's default (no sampler passed).
"""
import argparse
import json
import re
import time
from pathlib import Path

from datasets import load_dataset
from mlx_lm import generate, load

SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


# ---------- answer extraction ----------

def normalize_number(s):
    """Turn '1,234.50', '$12', '12.' or '\\text{18}' into a float, else None."""
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    # if the boxed content holds several numbers, take the last one
    try:
        return float(m[-1])
    except ValueError:
        return None


def last_boxed(text):
    """Content of the last \\boxed{...}, handling nested braces. None if absent."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth, start = 1, i
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None  # unterminated, usually a truncated generation
    return text[start : i - 1]


def last_number(text):
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return normalize_number(m[-1]) if m else None


def extract_strict(text):
    """Counts only if the required \\boxed{} format is present."""
    return normalize_number(last_boxed(text))


def extract_lenient(text):
    """Boxed answer if present, otherwise the last number in the response."""
    boxed = normalize_number(last_boxed(text))
    return boxed if boxed is not None else last_number(text)


def gold_answer(answer_field):
    return normalize_number(answer_field.split("####")[-1])


def is_correct(pred, gold):
    return pred is not None and abs(pred - gold) < 1e-4


# ---------- main ----------

def build_prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter path")
    ap.add_argument("--max-tokens", type=int, default=512) # changed it from 400
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="runs/base")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    data = load_dataset("openai/gsm8k", "main", split="test")
    if args.limit:
        data = data.select(range(args.limit))

    n = len(data)
    strict_ok = lenient_ok = formatted = truncated = 0
    total_tokens = 0
    start = time.time()

    with open(out_dir / "samples.jsonl", "w") as f:
        for i, ex in enumerate(data):
            prompt = build_prompt(tokenizer, ex["question"])
            response = generate(
                model, tokenizer, prompt=prompt,
                max_tokens=args.max_tokens, verbose=False,
            )
            n_tok = len(tokenizer.encode(response))
            gold = gold_answer(ex["answer"])
            s_pred, l_pred = extract_strict(response), extract_lenient(response)

            s, l = is_correct(s_pred, gold), is_correct(l_pred, gold)
            has_fmt = last_boxed(response) is not None
            hit_cap = n_tok >= args.max_tokens

            strict_ok += s
            lenient_ok += l
            formatted += has_fmt
            truncated += hit_cap
            total_tokens += n_tok

            f.write(json.dumps({
                "idx": i, "question": ex["question"], "gold": gold,
                "response": response, "strict_pred": s_pred,
                "lenient_pred": l_pred, "strict_correct": s,
                "lenient_correct": l, "has_format": has_fmt,
                "truncated": hit_cap, "n_tokens": n_tok,
            }) + "\n")

            if (i + 1) % 25 == 0 or i + 1 == n:
                elapsed = time.time() - start
                print(f"[{i+1}/{n}] strict={strict_ok/(i+1):.3f} "
                      f"lenient={lenient_ok/(i+1):.3f} "
                      f"{elapsed/(i+1):.1f}s/sample")

    summary = {
        "model": args.model, "adapter": args.adapter, "n": n,
        "max_tokens": args.max_tokens, "system_prompt": SYSTEM_PROMPT,
        "strict_acc": strict_ok / n, "lenient_acc": lenient_ok / n,
        "format_rate": formatted / n, "truncated_rate": truncated / n,
        "mean_response_tokens": total_tokens / n,
        "wall_clock_s": time.time() - start,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()