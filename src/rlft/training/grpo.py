"""GRPO training with LoRA."""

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
from rlft.config import GRPOConfig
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
from rlft.objectives import completion_logprobs, grpo_loss
from rlft.rewards import compute_reward
from rlft.rollout import sample_batch

ZERO_STD = 1e-6
ADVANTAGE_EPS = 1e-4


def group_advantages(rewards):
    """Group-normalised advantages, or None when every reward in the group is equal."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
    if std < ZERO_STD:
        return None
    return [(r - mean) / (std + ADVANTAGE_EPS) for r in rewards]


class GRPOTrainer:
    def __init__(self, cfg: GRPOConfig):
        self.cfg = cfg
        random.seed(cfg.seed)
        mx.random.seed(cfg.seed)

        self.run_dir = Path("runs") / cfg.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

        self.model, self.tokenizer = load_model(cfg.model)
        self.ref_model, _ = load_model(cfg.model)
        self.ref_model.freeze()
        self.num_layers, self.lora_params = attach_lora(self.model, cfg.rank, cfg.scale)
        print(f"trainable LoRA params: {count_trainable(self.model) / 1e6:.2f}M")

        self.eos_ids = get_eos_ids(self.tokenizer)
        self.optimizer = optim.Adam(learning_rate=cfg.lr)
        self.loss_and_grad = nn.value_and_grad(self.model, grpo_loss)

        self.train_set, val = split_train_val(cfg.split_seed, cfg.val_size, cfg.data_seed)
        self.val_examples = [val[i] for i in range(min(cfg.eval_n, len(val)))]
        self.log_file = open(self.run_dir / "metrics.jsonl", "a")

    def train(self):
        cfg = self.cfg
        t_start = time.time()
        if cfg.eval_every:
            self.evaluate(0)
        for step in range(1, cfg.steps + 1):
            self.train_step(step)
            if cfg.eval_every and step % cfg.eval_every == 0:
                self.evaluate(step)
            if cfg.save_every and step % cfg.save_every == 0:
                self.save()
        self.save()
        print(f"done in {(time.time() - t_start) / 60:.1f} min -> {self.run_dir / 'adapter'}")
        self.log_file.close()

    def train_step(self, step):
        cfg = self.cfg
        P, G = cfg.prompts_per_step, cfg.group_size
        t0 = time.time()
        batch = [self.train_set[((step - 1) * P + k) % len(self.train_set)] for k in range(P)]
        prompts = [
            self.tokenizer.encode(build_prompt(self.tokenizer, ex["question"])) for ex in batch
        ]

        gen_start = time.time()
        comps_all, truncs_all = sample_batch(
            self.model,
            prompts,
            G,
            cfg.max_tokens,
            cfg.temp,
            self.eos_ids,
            max_batch_seqs=cfg.max_batch_seqs,
        )
        t_gen = time.time() - gen_start

        rewards_all, lens_all, trunc_all = [], [], []
        kl_vals, loss_vals = [], []
        groups_zero_var = 0
        acc_grads = None
        t_train = 0.0
        for ex, prompt_ids, comps, truncs in zip(batch, prompts, comps_all, truncs_all):
            gold = gold_answer(ex["answer"])
            rewards = [
                compute_reward(decode(self.tokenizer, ids, self.eos_ids), gold, cfg.reward)
                for ids in comps
            ]
            lens_all += [len(ids) for ids in comps]
            trunc_all += list(truncs)
            rewards_all += rewards

            advs = group_advantages(rewards)
            if advs is None:
                groups_zero_var += 1
                continue

            tt = time.time()
            acc_grads, losses, kls = self.accumulate_group(prompt_ids, comps, advs, acc_grads)
            loss_vals += losses
            kl_vals += kls
            t_train += time.time() - tt
            clear_cache()

        gnorm = 0.0
        if acc_grads is not None:
            acc_grads, gnorm = optim.clip_grad_norm(acc_grads, cfg.max_grad_norm)
            self.optimizer.update(self.model, acc_grads)
            mx.eval(self.model.parameters(), self.optimizer.state)
            gnorm = float(gnorm)
        clear_cache()

        rec = {
            "step": step,
            "reward_mean": sum(rewards_all) / len(rewards_all),
            "resp_len_mean": sum(lens_all) / len(lens_all),
            "truncated_frac": sum(trunc_all) / len(trunc_all),
            "zero_var_group_frac": groups_zero_var / len(batch),
            "kl": sum(kl_vals) / len(kl_vals) if kl_vals else 0.0,
            "loss": sum(loss_vals) / len(loss_vals) if loss_vals else 0.0,
            "grad_norm": gnorm,
            "t_gen_s": t_gen,
            "t_train_s": t_train,
            "t_step_s": time.time() - t0,
        }
        self.log(rec)
        print(
            f"step {step}/{cfg.steps} reward={rec['reward_mean']:.3f} "
            f"len={rec['resp_len_mean']:.0f} trunc={rec['truncated_frac']:.2f} "
            f"zero_var={rec['zero_var_group_frac']:.2f} kl={rec['kl']:.4f} "
            f"gnorm={gnorm:.2f} | gen {t_gen:.0f}s train {t_train:.0f}s"
        )

    def accumulate_group(self, prompt_ids, comps, advs, acc_grads):
        """Add one group's gradients to `acc_grads`, one sample at a time to bound memory."""
        cfg = self.cfg
        P, G = cfg.prompts_per_step, cfg.group_size
        losses, kls = [], []
        for ids, adv in zip(comps, advs):
            ref_lp = completion_logprobs(self.ref_model, prompt_ids, ids, cfg.temp)
            mx.eval(ref_lp)
            (loss, kl), grads = self.loss_and_grad(
                self.model, prompt_ids, ids, adv, ref_lp, cfg.beta, cfg.temp, 1.0 / (P * G)
            )
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
            mx.eval(acc_grads, loss, kl)
            losses.append(loss.item() * P * G)
            kls.append(kl.item())
        return acc_grads, losses, kls

    def evaluate(self, step):
        cfg = self.cfg
        acc, mean_len = greedy_eval(
            self.model, self.tokenizer, self.val_examples, cfg.max_tokens, self.eos_ids
        )
        self.log({"step": step, "val_acc": acc, "val_mean_tokens": mean_len})
        print(f"  [eval step {step}] val_acc={acc:.3f} mean_tokens={mean_len:.0f}")

    def log(self, rec):
        self.log_file.write(json.dumps(rec) + "\n")
        self.log_file.flush()

    def save(self):
        save_adapter(self.model, self.run_dir / "adapter", self.num_layers, self.lora_params)


def train(cfg: GRPOConfig):
    GRPOTrainer(cfg).train()
