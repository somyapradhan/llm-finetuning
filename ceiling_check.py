"""Headroom check: how much could RL possibly add for this model?

Samples K completions per problem on the held-out validation split and reports

  greedy accuracy          what the eval harness measures
  sampled accuracy         mean correctness of single samples at temperature T
                           (what GRPO's training reward looks like)
  majority-vote@K          answer chosen by voting over the K samples
  pass@K                   at least one of K samples is correct (upper bound)
  pass-rate histogram      how many problems are always / never / sometimes solved
                           (the "sometimes" ones are where GRPO gets a signal)

Reading it: RL mostly sharpens what the model can already do, so
maj@K - greedy is a rough guide to the gain available without new skills.
If it is ~2 points, expect small gains; if ~5+, there is room.

    python ceiling_check.py --n 500 --k 8 --out runs/ceiling_base
    python ceiling_check.py --n 500 --k 8 --adapter runs/<run>/adapter --out runs/ceiling_<run>

The split matches grpo.py: GSM8K train, shuffled with --split-seed, first
--n problems. Train grpo.py with --val-size >= n so none of them are trained on.
Per-problem samples are saved to <out>/samples.jsonl (reusable for filtering
by difficulty and for rejection-sampling fine-tuning).
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx

from common import build_prompt, extract_strict, gold_answer, is_correct, last_boxed
from rollout import get_eos_ids, sample_batch


def decode(tokenizer, ids, eos_ids):
    return tokenizer.decode([t for t in ids if t not in eos_ids])


def majority_answer(preds):
    """Most common non-None answer (ties -> the one seen first)."""
    votes = Counter(p for p in preds if p is not None)
    if not votes:
        return None
    best = max(votes.values())
    return next(p for p in preds if p is not None and votes[p] == best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=500, help="validation problems")
    ap.add_argument("--k", type=int, default=8, help="samples per problem")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-batch-seqs", type=int, default=256)
    ap.add_argument("--out", default="runs/ceiling_base")
    args = ap.parse_args()

    from datasets import load_dataset
    from mlx_lm import load

    mx.random.seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    eos_ids = get_eos_ids(tokenizer)
    data = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=args.split_seed)
    examples = [data[i] for i in range(args.n)]
    prompts = [tokenizer.encode(build_prompt(tokenizer, ex["question"])) for ex in examples]
    golds = [gold_answer(ex["answer"]) for ex in examples]
    K, N = args.k, args.n
    per = max(1, args.max_batch_seqs // K)

    t0 = time.time()
    # --- greedy (one sample per problem) ---
    greedy_ok, greedy_tokens = 0, 0
    for i in range(0, N, args.max_batch_seqs):
        sl = slice(i, i + args.max_batch_seqs)
        comps, _ = sample_batch(model, prompts[sl], 1, args.max_tokens, 0.0, eos_ids,
                                max_batch_seqs=args.max_batch_seqs)
        for g, group in zip(golds[sl], comps):
            ids = group[0]
            greedy_ok += is_correct(extract_strict(decode(tokenizer, ids, eos_ids)), g)
            greedy_tokens += len(ids)
    print(f"greedy done in {time.time() - t0:.0f}s: {greedy_ok / N:.3f}")

    # --- K samples per problem ---
    records, formatted, truncated, total_samples, total_tokens = [], 0, 0, 0, 0
    for i in range(0, N, per):
        comps, truncs = sample_batch(model, prompts[i:i + per], K, args.max_tokens,
                                     args.temp, eos_ids, max_batch_seqs=args.max_batch_seqs)
        for j, (group, tr) in enumerate(zip(comps, truncs)):
            idx = i + j
            texts = [decode(tokenizer, ids, eos_ids) for ids in group]
            preds = [extract_strict(t) for t in texts]
            correct = [is_correct(p, golds[idx]) for p in preds]
            formatted += sum(last_boxed(t) is not None for t in texts)
            truncated += sum(tr)
            total_samples += K
            total_tokens += sum(len(ids) for ids in group)
            records.append({
                "idx": idx, "question": examples[idx]["question"], "gold": golds[idx],
                "responses": texts, "preds": preds, "correct": correct,
                "maj_pred": majority_answer(preds), "n_correct": sum(correct),
            })
        print(f"[{min(i + per, N)}/{N}] sampled, {time.time() - t0:.0f}s elapsed")

    with open(out_dir / "samples.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    sampled_acc = sum(r["n_correct"] for r in records) / total_samples
    pass_k = sum(r["n_correct"] > 0 for r in records) / N
    maj_k = sum(is_correct(r["maj_pred"], r["gold"]) for r in records) / N
    greedy_acc = greedy_ok / N
    hist = Counter(r["n_correct"] for r in records)
    never, always = hist.get(0, 0) / N, hist.get(K, 0) / N
    se = lambda p: (p * (1 - p) / N) ** 0.5

    summary = {
        "model": args.model, "adapter": args.adapter, "n": N, "k": K, "temp": args.temp,
        "greedy_acc": greedy_acc, "sampled_acc": sampled_acc,
        f"maj@{K}": maj_k, f"pass@{K}": pass_k,
        "maj_minus_greedy": maj_k - greedy_acc,
        "frac_never_solved": never, "frac_always_solved": always,
        "frac_informative": 1 - never - always,
        "format_rate": formatted / total_samples, "truncated_rate": truncated / total_samples,
        "mean_sample_tokens": total_tokens / total_samples,
        "pass_count_hist": {str(c): hist.get(c, 0) for c in range(K + 1)},
        "wall_clock_s": time.time() - t0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== ceiling check ===")
    print(f"problems: {N}   samples/problem: {K}   temp: {args.temp}   (std. error on any accuracy ~ +/-{se(greedy_acc) * 100:.1f} pts)")
    print(f"greedy accuracy        : {greedy_acc:.3f}")
    print(f"sampled accuracy       : {sampled_acc:.3f}   (single sample at T={args.temp})")
    print(f"majority-vote@{K:<2}       : {maj_k:.3f}   ({(maj_k - greedy_acc) * 100:+.1f} pts vs greedy)")
    print(f"pass@{K:<2}                : {pass_k:.3f}   (upper bound)")
    print(f"never solved           : {never:.2f}   always solved: {always:.2f}   "
          f"informative (some, not all): {1 - never - always:.2f}")
    print(f"=> a group of {K} has no learning signal ~{(never + always) * 100:.0f}% of the time")
    print("correct-count histogram: " + ", ".join(f"{c}:{hist.get(c, 0)}" for c in range(K + 1)))
    print(f"format rate {formatted / total_samples:.3f}   truncated {truncated / total_samples:.3f}   "
          f"mean tokens {total_tokens / total_samples:.0f}   wall clock {time.time() - t0:.0f}s")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()