"""Rejection-sampling fine-tuning: sample, keep correct completions, fine-tune on them."""

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from rlft.answers import build_prompt, gold_answer
from rlft.config import RFTConfig
from rlft.data import split_train_val
from rlft.evaluation import decode, greedy_eval
from rlft.modeling import (
    attach_lora,
    clear_cache,
    count_trainable,
    get_eos_ids,
    load_model,
    save_adapter,
)
from rlft.objectives import sft_loss
from rlft.rewards import compute_reward
from rlft.rollout import sample_batch

SAMPLES_FILE = "rft_samples.jsonl"


def run(cfg: RFTConfig):
    run_dir = Path("runs") / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    if cfg.phase in ("all", "sample"):
        sample_phase(cfg, run_dir)
    if cfg.phase in ("all", "train"):
        train_phase(cfg, run_dir)


def sample_phase(cfg, run_dir):
    """Sample from the base model and store the correct completions of each prompt."""
    path = run_dir / SAMPLES_FILE
    if path.exists() and not cfg.resample:
        print(f"{path} exists, reusing it (pass --resample to redo the sampling)")
        return
    mx.random.seed(cfg.seed)
    model, tokenizer = load_model(cfg.model)
    eos_ids = get_eos_ids(tokenizer)
    train, _ = split_train_val(cfg.split_seed, cfg.val_size)
    n = min(cfg.prompts, len(train))
    G, per_call = cfg.group_size, cfg.prompts_per_call
    t0, n_correct_total, n_samples = time.time(), 0, 0

    with open(path, "w") as f:
        for lo in range(0, n, per_call):
            batch = [train[i] for i in range(lo, min(lo + per_call, n))]
            prompts = [tokenizer.encode(build_prompt(tokenizer, ex["question"])) for ex in batch]
            comps, _ = sample_batch(
                model,
                prompts,
                G,
                cfg.max_tokens,
                cfg.temp,
                eos_ids,
                max_batch_seqs=cfg.max_batch_seqs,
            )
            for j, (ex, group) in enumerate(zip(batch, comps)):
                gold = gold_answer(ex["answer"])
                good = [
                    ids
                    for ids in group
                    if compute_reward(decode(tokenizer, ids, eos_ids), gold, "correct") == 1.0
                ]
                n_correct_total += len(good)
                n_samples += G
                rec = {"i": lo + j, "n_total": G, "n_correct": len(good), "correct": good}
                f.write(json.dumps(rec) + "\n")
            f.flush()
            clear_cache()
            print(
                f"[{min(lo + per_call, n)}/{n}] sampled, "
                f"running accuracy {n_correct_total / n_samples:.3f}, {time.time() - t0:.0f}s"
            )
    print(
        f"sampling done: {n_samples} samples, {n_correct_total} correct "
        f"({n_correct_total / n_samples:.3f})"
    )


def build_sft_examples(run_dir, train, tokenizer, cfg):
    """Up to `max_per_prompt` distinct correct completions per prompt, as (prompt, completion)."""
    rng = random.Random(cfg.seed)
    examples, prompts_used = [], 0
    for line in (run_dir / SAMPLES_FILE).read_text().splitlines():
        rec = json.loads(line)
        unique = list({tuple(ids): ids for ids in rec["correct"]}.values())
        if not unique:
            continue
        rng.shuffle(unique)
        prompt_ids = tokenizer.encode(build_prompt(tokenizer, train[rec["i"]]["question"]))
        examples += [(prompt_ids, ids) for ids in unique[: cfg.max_per_prompt]]
        prompts_used += 1
    print(
        f"SFT set: {len(examples)} samples from {prompts_used} prompts "
        f"(max {cfg.max_per_prompt} distinct correct per prompt)"
    )
    return examples


def sft_step(model, loss_and_grad, optimizer, batch_examples, max_grad_norm):
    """One optimizer step on a batch, accumulating gradients one sample at a time."""
    B = len(batch_examples)
    acc_grads, losses = None, []
    for prompt_ids, completion_ids in batch_examples:
        loss, grads = loss_and_grad(model, prompt_ids, completion_ids, 1.0 / B)
        if acc_grads is None:
            acc_grads = grads
        else:
            acc_grads = tree_map(lambda a, g: a + g, acc_grads, grads)
        mx.eval(acc_grads, loss)
        losses.append(loss.item() * B)
    acc_grads, gnorm = optim.clip_grad_norm(acc_grads, max_grad_norm)
    optimizer.update(model, acc_grads)
    mx.eval(model.parameters(), optimizer.state)
    clear_cache()
    return sum(losses) / len(losses), float(gnorm)


def train_phase(cfg, run_dir):
    random.seed(cfg.seed)
    mx.random.seed(cfg.seed)
    model, tokenizer = load_model(cfg.model)
    eos_ids = get_eos_ids(tokenizer)
    train, val = split_train_val(cfg.split_seed, cfg.val_size)
    examples = build_sft_examples(run_dir, train, tokenizer, cfg)

    num_layers, lora_params = attach_lora(model, cfg.rank, cfg.scale)
    print(f"trainable LoRA params: {count_trainable(model) / 1e6:.2f}M")
    loss_and_grad = nn.value_and_grad(model, sft_loss)
    optimizer = optim.Adam(learning_rate=cfg.lr)
    val_examples = [val[i] for i in range(min(cfg.eval_n, len(val)))]
    log_file = open(run_dir / "metrics.jsonl", "a")

    def log(rec):
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()

    def evaluate(step):
        acc, mean_len = greedy_eval(model, tokenizer, val_examples, cfg.max_tokens, eos_ids)
        log({"step": step, "val_acc": acc, "val_mean_tokens": mean_len})
        print(f"  [eval step {step}] val_acc={acc:.3f} mean_tokens={mean_len:.0f}")

    def save():
        save_adapter(model, run_dir / "adapter", num_layers, lora_params)

    B = cfg.batch_size
    total_steps = cfg.epochs * (len(examples) // B)
    print(f"{total_steps} optimizer steps of {B} samples")
    if cfg.eval_every:
        evaluate(0)
    step, t0 = 0, time.time()
    for _ in range(cfg.epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        for b in range(0, len(order) - B + 1, B):
            step += 1
            batch_examples = [examples[k] for k in order[b : b + B]]
            loss, gnorm = sft_step(
                model, loss_and_grad, optimizer, batch_examples, cfg.max_grad_norm
            )
            rec = {"step": step, "loss": loss, "grad_norm": gnorm, "t_elapsed_s": time.time() - t0}
            log(rec)
            if step % 10 == 0:
                print(
                    f"step {step}/{total_steps} loss={rec['loss']:.4f} "
                    f"gnorm={rec['grad_norm']:.2f} {rec['t_elapsed_s'] / 60:.1f} min"
                )
            if cfg.eval_every and step % cfg.eval_every == 0:
                evaluate(step)
                save()
    save()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {run_dir / 'adapter'}")
    log_file.close()
