"""Headroom check: greedy, sampled, majority-vote and pass@k accuracy on validation problems."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx

from rlft.answers import build_prompt, extract_strict, gold_answer, is_correct, last_boxed
from rlft.data import split_train_val
from rlft.evaluation import decode
from rlft.modeling import get_eos_ids, load_model
from rlft.rollout import sample_batch


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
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
    return ap.parse_args()


def majority_answer(preds):
    """Most common non-None answer; ties go to the one seen first."""
    votes = Counter(p for p in preds if p is not None)
    if not votes:
        return None
    best = max(votes.values())
    return next(p for p in preds if p is not None and votes[p] == best)


def greedy_accuracy(model, tokenizer, prompts, golds, eos_ids, args):
    correct = 0
    for i in range(0, len(prompts), args.max_batch_seqs):
        sl = slice(i, i + args.max_batch_seqs)
        comps, _ = sample_batch(
            model,
            prompts[sl],
            1,
            args.max_tokens,
            0.0,
            eos_ids,
            max_batch_seqs=args.max_batch_seqs,
        )
        for gold, group in zip(golds[sl], comps):
            correct += is_correct(extract_strict(decode(tokenizer, group[0], eos_ids)), gold)
    return correct / len(prompts)


def sample_problems(model, tokenizer, examples, prompts, golds, eos_ids, args, t0):
    """Draw k samples per problem; returns per-problem records and aggregate counts."""
    K, N = args.k, len(prompts)
    per_call = max(1, args.max_batch_seqs // K)
    records = []
    counts = {"formatted": 0, "truncated": 0, "samples": 0, "tokens": 0}
    for i in range(0, N, per_call):
        comps, truncs = sample_batch(
            model,
            prompts[i : i + per_call],
            K,
            args.max_tokens,
            args.temp,
            eos_ids,
            max_batch_seqs=args.max_batch_seqs,
        )
        for j, (group, trunc) in enumerate(zip(comps, truncs)):
            idx = i + j
            texts = [decode(tokenizer, ids, eos_ids) for ids in group]
            preds = [extract_strict(t) for t in texts]
            correct = [is_correct(p, golds[idx]) for p in preds]
            counts["formatted"] += sum(last_boxed(t) is not None for t in texts)
            counts["truncated"] += sum(trunc)
            counts["samples"] += K
            counts["tokens"] += sum(len(ids) for ids in group)
            records.append(
                {
                    "idx": idx,
                    "question": examples[idx]["question"],
                    "gold": golds[idx],
                    "responses": texts,
                    "preds": preds,
                    "correct": correct,
                    "maj_pred": majority_answer(preds),
                    "n_correct": sum(correct),
                }
            )
        print(f"[{min(i + per_call, N)}/{N}] sampled, {time.time() - t0:.0f}s elapsed")
    return records, counts


def main():
    args = parse_args()
    mx.random.seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(args.model, args.adapter)
    eos_ids = get_eos_ids(tokenizer)
    _, val = split_train_val(args.split_seed, args.n)
    examples = [val[i] for i in range(args.n)]
    prompts = [tokenizer.encode(build_prompt(tokenizer, ex["question"])) for ex in examples]
    golds = [gold_answer(ex["answer"]) for ex in examples]
    K, N = args.k, args.n

    t0 = time.time()
    greedy_acc = greedy_accuracy(model, tokenizer, prompts, golds, eos_ids, args)
    print(f"greedy done in {time.time() - t0:.0f}s: {greedy_acc:.3f}")

    records, counts = sample_problems(model, tokenizer, examples, prompts, golds, eos_ids, args, t0)
    with open(out_dir / "samples.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    total = counts["samples"]
    sampled_acc = sum(r["n_correct"] for r in records) / total
    pass_k = sum(r["n_correct"] > 0 for r in records) / N
    maj_k = sum(is_correct(r["maj_pred"], r["gold"]) for r in records) / N
    hist = Counter(r["n_correct"] for r in records)
    never, always = hist.get(0, 0) / N, hist.get(K, 0) / N
    std_err = (greedy_acc * (1 - greedy_acc) / N) ** 0.5

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "n": N,
        "k": K,
        "temp": args.temp,
        "greedy_acc": greedy_acc,
        "sampled_acc": sampled_acc,
        f"maj@{K}": maj_k,
        f"pass@{K}": pass_k,
        "maj_minus_greedy": maj_k - greedy_acc,
        "frac_never_solved": never,
        "frac_always_solved": always,
        "frac_informative": 1 - never - always,
        "format_rate": counts["formatted"] / total,
        "truncated_rate": counts["truncated"] / total,
        "mean_sample_tokens": counts["tokens"] / total,
        "pass_count_hist": {str(c): hist.get(c, 0) for c in range(K + 1)},
        "wall_clock_s": time.time() - t0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== ceiling check ===")
    print(
        f"problems: {N}   samples/problem: {K}   temp: {args.temp}   "
        f"(std. error on any accuracy ~ +/-{std_err * 100:.1f} pts)"
    )
    print(f"greedy accuracy        : {greedy_acc:.3f}")
    print(f"sampled accuracy       : {sampled_acc:.3f}   (single sample at T={args.temp})")
    gap = (maj_k - greedy_acc) * 100
    print(f"majority-vote@{K:<2}       : {maj_k:.3f}   ({gap:+.1f} pts vs greedy)")
    print(f"pass@{K:<2}                : {pass_k:.3f}   (upper bound)")
    print(
        f"never solved           : {never:.2f}   always solved: {always:.2f}   "
        f"informative (some, not all): {1 - never - always:.2f}"
    )
    print(f"=> a group of {K} has no learning signal ~{(never + always) * 100:.0f}% of the time")
    print("correct-count histogram: " + ", ".join(f"{c}:{hist.get(c, 0)}" for c in range(K + 1)))
    print(
        f"format rate {counts['formatted'] / total:.3f}   "
        f"truncated {counts['truncated'] / total:.3f}   "
        f"mean tokens {counts['tokens'] / total:.0f}   wall clock {time.time() - t0:.0f}s"
    )
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
