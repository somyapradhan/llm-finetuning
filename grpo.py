"""Minimal GRPO with LoRA in MLX, written from scratch (no RL library).

One iteration:
  1. sample G completions for each of P prompts from the current policy
  2. reward each completion (common.compute_reward)
  3. advantage = (r - group mean) / (group std + eps); groups where every
     sample got the same reward carry zero signal and are skipped (and counted)
  4. loss per sample = -A * mean_t[logp_t] + beta * mean_t[KL_t]
     (one gradient step per batch of rollouts => policy is exactly on-policy,
      so the PPO ratio is 1 and clipping is unnecessary)
  5. one optimizer step on the accumulated gradient

Smoke test (a few minutes; checks plumbing and timing, not learning):
    python grpo.py --name smoke --steps 3 --prompts-per-step 2 --group-size 4 \
        --eval-every 0 --max-tokens 256

Real run:
    python grpo.py --name grpo_s0 --steps 100 --seed 0
Then evaluate with the SAME harness as the baseline:
    python eval_gsm8k.py --max-tokens 512 --adapter runs/grpo_s0/adapter --out runs/grpo_s0/eval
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
from mlx_lm.models.cache import make_prompt_cache

from common import (
    REWARD_MODES, build_prompt, compute_reward, extract_strict, gold_answer,
    is_correct,
)

try:  # location differs across mlx-lm versions
    from mlx_lm.generate import generate_step
except ImportError:
    from mlx_lm.utils import generate_step


def clear_cache():
    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if fn:
        fn()


def get_eos_ids(tokenizer):
    ids = getattr(tokenizer, "eos_token_ids", None)
    if ids is None:
        ids = {tokenizer.eos_token_id}
    return set(ids)


# ---------- rollouts ----------

def sample_completion(model, prompt_ids, max_tokens, sampler, eos_ids):
    """Sample one completion. Returns (token ids incl. EOS if emitted, truncated?)."""
    out = []
    for tok, _ in generate_step(
        mx.array(prompt_ids), model, max_tokens=max_tokens, sampler=sampler
    ):
        t = int(tok)
        out.append(t)
        if t in eos_ids:
            break
    truncated = len(out) >= max_tokens and out[-1] not in eos_ids
    return out, truncated


def sample_group(model, prompt_ids, G, max_tokens, temp, eos_ids, return_logprobs=False):
    """Sample G completions for ONE prompt in a single batched decode.

    All G sequences share the same prompt, so they stay aligned in length and
    need no padding. A KV cache means the prompt is processed once (prefill);
    every later step feeds only the newest token and reuses the cached keys
    and values of everything before it.

    temp > 0 samples from softmax(logits / temp); temp == 0 is greedy.
    Returns (completions, truncated_flags[, per-token logprobs at `temp`]).
    Each completion includes its EOS token if one was emitted.
    """
    seqs = mx.broadcast_to(mx.array(prompt_ids)[None], (G, len(prompt_ids)))
    cache = make_prompt_cache(model)
    logits = model(seqs, cache=cache)[:, -1, :].astype(mx.float32)

    out = [[] for _ in range(G)]
    lps = [[] for _ in range(G)]
    done = [False] * G
    for n in range(max_tokens):
        if temp > 0:
            scaled = logits / temp
            tok = mx.random.categorical(scaled)
        else:
            scaled = logits
            tok = mx.argmax(logits, axis=-1)
        if return_logprobs:
            lp = mx.take_along_axis(scaled, tok[:, None], axis=-1).squeeze(-1) \
                - mx.logsumexp(scaled, axis=-1)
            mx.eval(tok, lp)
            lp = lp.tolist()
        else:
            mx.eval(tok)
        for i, t in enumerate(tok.tolist()):
            if not done[i]:
                out[i].append(t)
                if return_logprobs:
                    lps[i].append(lp[i])
                if t in eos_ids:
                    done[i] = True
        if all(done) or n == max_tokens - 1:
            break
        logits = model(tok[:, None], cache=cache)[:, -1, :].astype(mx.float32)

    truncated = [not d for d in done]  # never emitted EOS within max_tokens
    return (out, truncated, lps) if return_logprobs else (out, truncated)


def decode(tokenizer, ids, eos_ids):
    ids = [t for t in ids if t not in eos_ids]
    return tokenizer.decode(ids)


# ---------- log-probs and loss ----------

def completion_logprobs(model, prompt_ids, completion_ids, temp):
    """log pi(completion_t | prompt, completion_<t), at sampling temperature `temp`.

    Dividing logits by the sampling temperature keeps the training distribution
    equal to the one the samples were actually drawn from.
    """
    n_prompt = len(prompt_ids)
    ids = mx.array(prompt_ids + completion_ids)[None]            # (1, L)
    logits = model(ids[:, :-1])                                   # (1, L-1, V)
    # logits[j] predicts ids[j+1]; completion tokens start at index n_prompt
    logits = logits[0, n_prompt - 1:, :].astype(mx.float32) / temp  # (T, V)
    targets = ids[0, n_prompt:]                                   # (T,)
    chosen = mx.take_along_axis(logits, targets[:, None], axis=-1).squeeze(-1)
    return chosen - mx.logsumexp(logits, axis=-1)                 # (T,)


def grpo_loss(model, prompt_ids, completion_ids, adv, ref_lp, beta, temp, weight):
    lp = completion_logprobs(model, prompt_ids, completion_ids, temp)
    d = ref_lp - lp
    kl = mx.exp(d) - d - 1.0                       # k3 estimator, >= 0
    loss = -(adv * lp.mean()) + beta * kl.mean()
    return loss * weight, kl.mean()


# ---------- evaluation on held-out TRAIN problems (never the test set) ----------

def greedy_eval(model, tokenizer, examples, max_tokens, eos_ids):
    correct, toks = 0, 0
    for ex in examples:
        p_ids = tokenizer.encode(build_prompt(tokenizer, ex["question"]))
        out, _ = sample_completion(model, p_ids, max_tokens, None, eos_ids)  # greedy
        text = decode(tokenizer, out, eos_ids)
        correct += is_correct(extract_strict(text), gold_answer(ex["answer"]))
        toks += len(out)
    return correct / len(examples), toks / len(examples)


# ---------- adapter saving (loadable by mlx_lm.load(adapter_path=...)) ----------

def save_adapter(model, out_dir, num_layers, lora_params):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(out_dir / "adapters.safetensors"),
        dict(tree_flatten(model.trainable_parameters())),
    )
    (out_dir / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": lora_params,
    }, indent=2))


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--name", default="grpo_s0", help="run dir: runs/<name>")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.02, help="KL penalty weight")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--reward", choices=REWARD_MODES, default="correct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=25, help="0 disables")
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=50)
    args = ap.parse_args()

    from datasets import load_dataset
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    random.seed(args.seed)
    mx.random.seed(args.seed)

    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # policy (LoRA on every layer) and frozen reference (for the KL term)
    model, tokenizer = load(args.model)
    ref_model, _ = load(args.model)
    ref_model.freeze()
    num_layers = len(model.layers)
    lora_params = {"rank": args.rank, "scale": args.scale, "dropout": 0.0}
    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_params)
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"trainable LoRA params: {n_train/1e6:.2f}M")

    eos_ids = get_eos_ids(tokenizer)
    optimizer = optim.Adam(learning_rate=args.lr)
    loss_and_grad = nn.value_and_grad(model, grpo_loss)

    # train / held-out split from the GSM8K TRAIN set (test set stays untouched)
    data = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=args.seed)
    val = data.select(range(args.val_size))
    train = data.select(range(args.val_size, len(data)))
    val_examples = [val[i] for i in range(min(args.eval_n, len(val)))]

    P, G = args.prompts_per_step, args.group_size
    log_f = open(run_dir / "metrics.jsonl", "a")
    t_start = time.time()

    def run_eval(step):
        acc, mean_len = greedy_eval(model, tokenizer, val_examples, args.max_tokens, eos_ids)
        rec = {"step": step, "val_acc": acc, "val_mean_tokens": mean_len}
        print(f"  [eval step {step}] val_acc={acc:.3f} mean_tokens={mean_len:.0f}")
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()

    if args.eval_every:
        run_eval(0)

    for step in range(1, args.steps + 1):
        t0 = time.time()
        rewards_all, lens_all, trunc_all = [], [], []
        groups_total = groups_zero_var = 0
        acc_grads, kl_vals, loss_vals = None, [], []
        t_gen = t_train = 0.0

        for k in range(P):
            ex = train[((step - 1) * P + k) % len(train)]
            gold = gold_answer(ex["answer"])
            prompt_ids = tokenizer.encode(build_prompt(tokenizer, ex["question"]))

            # --- rollouts (policy = current LoRA weights; fixed within the step) ---
            tg = time.time()
            comps, truncs = sample_group(
                model, prompt_ids, G, args.max_tokens, args.temp, eos_ids)
            rewards = []
            for ids, trunc in zip(comps, truncs):
                text = decode(tokenizer, ids, eos_ids)
                rewards.append(compute_reward(text, gold, args.reward))
                lens_all.append(len(ids)); trunc_all.append(trunc)
            t_gen += time.time() - tg
            rewards_all += rewards
            groups_total += 1

            mean_r = sum(rewards) / G
            std_r = (sum((r - mean_r) ** 2 for r in rewards) / G) ** 0.5
            if std_r < 1e-6:           # all samples tied -> zero gradient
                groups_zero_var += 1
                continue
            advs = [(r - mean_r) / (std_r + 1e-4) for r in rewards]

            # --- gradient accumulation, one sample at a time (keeps memory low) ---
            tt = time.time()
            for ids, adv in zip(comps, advs):
                ref_lp = completion_logprobs(ref_model, prompt_ids, ids, args.temp)
                mx.eval(ref_lp)
                (loss, kl), grads = loss_and_grad(
                    model, prompt_ids, ids, adv, ref_lp, args.beta, args.temp,
                    1.0 / (P * G),
                )
                acc_grads = grads if acc_grads is None else tree_map(
                    lambda a, b: a + b, acc_grads, grads)
                mx.eval(acc_grads, loss, kl)
                loss_vals.append(loss.item() * P * G); kl_vals.append(kl.item())
            t_train += time.time() - tt
            clear_cache()

        gnorm = 0.0
        if acc_grads is not None:
            acc_grads, gnorm = optim.clip_grad_norm(acc_grads, args.max_grad_norm)
            optimizer.update(model, acc_grads)
            mx.eval(model.parameters(), optimizer.state)
            gnorm = float(gnorm)
        clear_cache()

        rec = {
            "step": step,
            "reward_mean": sum(rewards_all) / len(rewards_all),
            "resp_len_mean": sum(lens_all) / len(lens_all),
            "truncated_frac": sum(trunc_all) / len(trunc_all),
            "zero_var_group_frac": groups_zero_var / groups_total,
            "kl": sum(kl_vals) / len(kl_vals) if kl_vals else 0.0,
            "loss": sum(loss_vals) / len(loss_vals) if loss_vals else 0.0,
            "grad_norm": gnorm,
            "t_gen_s": t_gen, "t_train_s": t_train, "t_step_s": time.time() - t0,
        }
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        print(f"step {step}/{args.steps} reward={rec['reward_mean']:.3f} "
              f"len={rec['resp_len_mean']:.0f} trunc={rec['truncated_frac']:.2f} "
              f"zero_var={rec['zero_var_group_frac']:.2f} kl={rec['kl']:.4f} "
              f"gnorm={gnorm:.2f} | gen {t_gen:.0f}s train {t_train:.0f}s")

        if args.eval_every and step % args.eval_every == 0:
            run_eval(step)
        if args.save_every and step % args.save_every == 0:
            save_adapter(model, run_dir / "adapter", num_layers, lora_params)

    save_adapter(model, run_dir / "adapter", num_layers, lora_params)
    print(f"done in {(time.time() - t_start)/60:.1f} min -> {run_dir/'adapter'}")


if __name__ == "__main__":
    main()
