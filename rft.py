"""Rejection-sampling fine-tuning (RFT), one round: the non-RL baseline for GRPO.

  sample: for the SAME prompts GRPO sees (same order), draw G samples from the
          base model at temperature T, keep only the correct ones
  train : supervised fine-tune (LoRA, cross-entropy on the completion tokens) on
          those correct samples

Generation budget matches GRPO exactly: prompts x G samples from the base model
(default 4800 x 8 = 150 steps x 32 prompts x 8). GRPO also trains on the
incorrect samples (as negative advantage) and re-samples from the updated policy
every step; RFT does neither. Same LoRA config, same validation split.

    python rft.py --name rft_s0                    # sample, then train
    python rft.py --name rft_s0 --phase sample     # sampling only (resumable)
    python rft.py --name rft_s0 --phase train      # training only, from saved samples

Then evaluate exactly like the other runs:
    python eval_gsm8k.py --batch-size 64 --adapter runs/rft_s0/adapter --out runs/rft_s0/eval
    python compare_runs.py runs/base_batched runs/rft_s0/eval
"""
import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from common import build_prompt, compute_reward, gold_answer
from grpo import clear_cache, completion_logprobs, decode, greedy_eval, save_adapter
from rollout import get_eos_ids, sample_batch


def load_train_split(args):
    from datasets import load_dataset
    data = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=args.split_seed)
    return data.select(range(args.val_size, len(data))), data.select(range(args.val_size))


# ---------------------------------------------------------------- phase 1: sample

def sample_phase(args, run_dir):
    from mlx_lm import load

    path = run_dir / "rft_samples.jsonl"
    if path.exists() and not args.resample:
        print(f"{path} exists, reusing it (pass --resample to redo the sampling)")
        return
    mx.random.seed(args.seed)
    model, tokenizer = load(args.model)
    eos_ids = get_eos_ids(tokenizer)
    train, _ = load_train_split(args)
    n = min(args.prompts, len(train))
    G, per = args.group_size, args.prompts_per_call
    t0, n_correct_total, n_samples = time.time(), 0, 0

    with open(path, "w") as f:
        for lo in range(0, n, per):
            batch = [train[i] for i in range(lo, min(lo + per, n))]
            prompts = [tokenizer.encode(build_prompt(tokenizer, ex["question"])) for ex in batch]
            comps, _ = sample_batch(model, prompts, G, args.max_tokens, args.temp, eos_ids,
                                    max_batch_seqs=args.max_batch_seqs)
            for j, (ex, group) in enumerate(zip(batch, comps)):
                gold = gold_answer(ex["answer"])
                good = [ids for ids in group
                        if compute_reward(decode(tokenizer, ids, eos_ids), gold, "correct") == 1.0]
                n_correct_total += len(good); n_samples += G
                f.write(json.dumps({"i": lo + j, "n_total": G, "n_correct": len(good),
                                    "correct": good}) + "\n")
            f.flush()
            clear_cache()
            print(f"[{min(lo + per, n)}/{n}] sampled, running accuracy {n_correct_total / n_samples:.3f}, "
                  f"{time.time() - t0:.0f}s")
    print(f"sampling done: {n_samples} samples, {n_correct_total} correct ({n_correct_total / n_samples:.3f})")


# ---------------------------------------------------------------- phase 2: train

def train_phase(args, run_dir):
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    random.seed(args.seed)
    mx.random.seed(args.seed)
    model, tokenizer = load(args.model)
    eos_ids = get_eos_ids(tokenizer)
    train, val = load_train_split(args)

    # build the SFT set: up to max_per_prompt distinct correct completions per prompt
    rng = random.Random(args.seed)
    examples, prompts_used = [], 0
    for line in (run_dir / "rft_samples.jsonl").read_text().splitlines():
        rec = json.loads(line)
        uniq = list({tuple(ids): ids for ids in rec["correct"]}.values())
        if not uniq:
            continue
        rng.shuffle(uniq)
        p_ids = tokenizer.encode(build_prompt(tokenizer, train[rec["i"]]["question"]))
        examples += [(p_ids, ids) for ids in uniq[:args.max_per_prompt]]
        prompts_used += 1
    print(f"SFT set: {len(examples)} samples from {prompts_used} prompts "
          f"(max {args.max_per_prompt} distinct correct per prompt)")

    num_layers = len(model.layers)
    lora_params = {"rank": args.rank, "scale": args.scale, "dropout": 0.0}
    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_params)
    print(f"trainable LoRA params: {sum(v.size for _, v in tree_flatten(model.trainable_parameters())) / 1e6:.2f}M")

    def sft_loss(model, prompt_ids, completion_ids, weight):
        lp = completion_logprobs(model, prompt_ids, completion_ids, 1.0)
        return -lp.mean() * weight

    loss_and_grad = nn.value_and_grad(model, sft_loss)
    optimizer = optim.Adam(learning_rate=args.lr)
    val_examples = [val[i] for i in range(min(args.eval_n, len(val)))]
    log_f = open(run_dir / "metrics.jsonl", "a")

    def run_eval(step):
        acc, mean_len = greedy_eval(model, tokenizer, val_examples, args.max_tokens, eos_ids)
        log_f.write(json.dumps({"step": step, "val_acc": acc, "val_mean_tokens": mean_len}) + "\n")
        log_f.flush()
        print(f"  [eval step {step}] val_acc={acc:.3f} mean_tokens={mean_len:.0f}")

    B = args.batch_size
    total_steps = args.epochs * (len(examples) // B)
    print(f"{total_steps} optimizer steps of {B} samples")
    if args.eval_every:
        run_eval(0)
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        for b in range(0, len(order) - B + 1, B):
            step += 1
            acc_grads, losses = None, []
            for k in order[b:b + B]:
                p_ids, c_ids = examples[k]
                loss, grads = loss_and_grad(model, p_ids, c_ids, 1.0 / B)
                acc_grads = grads if acc_grads is None else tree_map(lambda a, g: a + g, acc_grads, grads)
                mx.eval(acc_grads, loss)
                losses.append(loss.item() * B)
            acc_grads, gnorm = optim.clip_grad_norm(acc_grads, args.max_grad_norm)
            optimizer.update(model, acc_grads)
            mx.eval(model.parameters(), optimizer.state)
            clear_cache()
            rec = {"step": step, "loss": sum(losses) / len(losses), "grad_norm": float(gnorm),
                   "t_elapsed_s": time.time() - t0}
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if step % 10 == 0:
                print(f"step {step}/{total_steps} loss={rec['loss']:.4f} gnorm={rec['grad_norm']:.2f} "
                      f"{rec['t_elapsed_s'] / 60:.1f} min")
            if args.eval_every and step % args.eval_every == 0:
                run_eval(step)
                save_adapter(model, run_dir / "adapter", num_layers, lora_params)
    save_adapter(model, run_dir / "adapter", num_layers, lora_params)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {run_dir / 'adapter'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--name", default="rft_s0")
    ap.add_argument("--phase", choices=["all", "sample", "train"], default="all")
    # sampling (matches GRPO's budget: 150 steps x 32 prompts x 8 samples)
    ap.add_argument("--prompts", type=int, default=4800)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prompts-per-call", type=int, default=32)
    ap.add_argument("--max-batch-seqs", type=int, default=256)
    ap.add_argument("--resample", action="store_true")
    # training
    ap.add_argument("--max-per-prompt", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=500)
    # data / seeds (same split as grpo.py)
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    if args.phase in ("all", "sample"):
        sample_phase(args, run_dir)
    if args.phase in ("all", "train"):
        train_phase(args, run_dir)


if __name__ == "__main__":
    main()
