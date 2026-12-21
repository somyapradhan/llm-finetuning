"""Evaluate a model (optionally with a LoRA adapter) on the GSM8K test set."""

import argparse
import json
import time
from pathlib import Path

from mlx_lm import generate

from rlft.answers import (
    SYSTEM_PROMPT,
    build_prompt,
    extract_lenient,
    extract_strict,
    gold_answer,
    is_correct,
    last_boxed,
)
from rlft.data import load_gsm8k
from rlft.evaluation import strip_eos
from rlft.modeling import get_eos_ids, load_model
from rlft.rollout import sample_batch


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter dir")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="problems decoded together (0 = one at a time)",
    )
    ap.add_argument("--out", default="runs/base")
    return ap.parse_args()


def generate_responses(model, tokenizer, data, args):
    """Yield (index, example, response text, token count, hit the token limit)."""
    n = len(data)
    if args.batch_size <= 0:
        for i, ex in enumerate(data):
            prompt = build_prompt(tokenizer, ex["question"])
            response = generate(
                model, tokenizer, prompt=prompt, max_tokens=args.max_tokens, verbose=False
            )
            n_tok = len(tokenizer.encode(response))
            yield i, ex, response, n_tok, n_tok >= args.max_tokens
        return

    eos_ids = get_eos_ids(tokenizer)
    for lo in range(0, n, args.batch_size):
        batch = [data[i] for i in range(lo, min(lo + args.batch_size, n))]
        prompts = [tokenizer.encode(build_prompt(tokenizer, ex["question"])) for ex in batch]
        comps, truncs = sample_batch(
            model, prompts, 1, args.max_tokens, 0.0, eos_ids, max_batch_seqs=args.batch_size
        )
        for k, (ex, group, tr) in enumerate(zip(batch, comps, truncs)):
            ids = strip_eos(group[0], eos_ids)
            yield lo + k, ex, tokenizer.decode(ids), len(ids), tr[0]


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(args.model, args.adapter)
    data = load_gsm8k("test")
    if args.limit:
        data = data.select(range(args.limit))

    n = len(data)
    strict_ok = lenient_ok = formatted = truncated = 0
    total_tokens = 0
    start = time.time()

    with open(out_dir / "samples.jsonl", "w") as f:
        for i, ex, response, n_tok, hit_cap in generate_responses(model, tokenizer, data, args):
            gold = gold_answer(ex["answer"])
            s_pred, l_pred = extract_strict(response), extract_lenient(response)
            strict_hit, lenient_hit = is_correct(s_pred, gold), is_correct(l_pred, gold)
            has_fmt = last_boxed(response) is not None

            strict_ok += strict_hit
            lenient_ok += lenient_hit
            formatted += has_fmt
            truncated += hit_cap
            total_tokens += n_tok

            record = {
                "idx": i,
                "question": ex["question"],
                "gold": gold,
                "response": response,
                "strict_pred": s_pred,
                "lenient_pred": l_pred,
                "strict_correct": strict_hit,
                "lenient_correct": lenient_hit,
                "has_format": has_fmt,
                "truncated": hit_cap,
                "n_tokens": n_tok,
            }
            f.write(json.dumps(record) + "\n")

            if (i + 1) % 25 == 0 or i + 1 == n:
                elapsed = time.time() - start
                print(
                    f"[{i + 1}/{n}] strict={strict_ok / (i + 1):.3f} "
                    f"lenient={lenient_ok / (i + 1):.3f} {elapsed / (i + 1):.1f}s/sample"
                )

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "n": n,
        "max_tokens": args.max_tokens,
        "system_prompt": SYSTEM_PROMPT,
        "batch_size": args.batch_size,
        "strict_acc": strict_ok / n,
        "lenient_acc": lenient_ok / n,
        "format_rate": formatted / n,
        "truncated_rate": truncated / n,
        "mean_response_tokens": total_tokens / n,
        "wall_clock_s": time.time() - start,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
