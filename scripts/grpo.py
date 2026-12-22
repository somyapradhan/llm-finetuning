"""Train a LoRA adapter with GRPO."""

import argparse

from rlft.config import GRPOConfig
from rlft.rewards import REWARD_MODES
from rlft.training.grpo import train

D = GRPOConfig


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=D.model)
    ap.add_argument("--name", default=D.name, help="run dir: runs/<name>")
    ap.add_argument("--steps", type=int, default=D.steps)
    ap.add_argument("--prompts-per-step", type=int, default=D.prompts_per_step)
    ap.add_argument("--group-size", type=int, default=D.group_size)
    ap.add_argument("--max-tokens", type=int, default=D.max_tokens)
    ap.add_argument("--temp", type=float, default=D.temp)
    ap.add_argument("--lr", type=float, default=D.lr)
    ap.add_argument("--beta", type=float, default=D.beta, help="KL penalty weight")
    ap.add_argument("--rank", type=int, default=D.rank)
    ap.add_argument("--scale", type=float, default=D.scale)
    ap.add_argument("--max-grad-norm", type=float, default=D.max_grad_norm)
    ap.add_argument("--reward", choices=REWARD_MODES, default=D.reward)
    ap.add_argument("--seed", type=int, default=D.seed)
    ap.add_argument(
        "--split-seed",
        type=int,
        default=D.split_seed,
        help="seed for the train/validation split; keep fixed across training seeds",
    )
    ap.add_argument(
        "--data-seed",
        type=int,
        default=D.data_seed,
        help="if set, shuffles the training problem order with this seed",
    )
    ap.add_argument("--val-size", type=int, default=D.val_size)
    ap.add_argument("--eval-every", type=int, default=D.eval_every, help="0 disables")
    ap.add_argument("--eval-n", type=int, default=D.eval_n)
    ap.add_argument("--save-every", type=int, default=D.save_every)
    ap.add_argument(
        "--max-batch-seqs",
        type=int,
        default=D.max_batch_seqs,
        help="max sequences decoded together (bounds memory)",
    )
    return ap.parse_args()


if __name__ == "__main__":
    train(GRPOConfig(**vars(parse_args())))
