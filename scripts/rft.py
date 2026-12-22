"""Rejection-sampling fine-tuning baseline."""

import argparse

from rlft.config import RFTConfig
from rlft.training.rft import run

D = RFTConfig


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=D.model)
    ap.add_argument("--name", default=D.name)
    ap.add_argument("--phase", choices=["all", "sample", "train"], default=D.phase)
    ap.add_argument("--prompts", type=int, default=D.prompts)
    ap.add_argument("--group-size", type=int, default=D.group_size)
    ap.add_argument("--temp", type=float, default=D.temp)
    ap.add_argument("--max-tokens", type=int, default=D.max_tokens)
    ap.add_argument("--prompts-per-call", type=int, default=D.prompts_per_call)
    ap.add_argument("--max-batch-seqs", type=int, default=D.max_batch_seqs)
    ap.add_argument("--resample", action="store_true")
    ap.add_argument("--max-per-prompt", type=int, default=D.max_per_prompt)
    ap.add_argument("--lr", type=float, default=D.lr)
    ap.add_argument("--batch-size", type=int, default=D.batch_size)
    ap.add_argument("--epochs", type=int, default=D.epochs)
    ap.add_argument("--rank", type=int, default=D.rank)
    ap.add_argument("--scale", type=float, default=D.scale)
    ap.add_argument("--max-grad-norm", type=float, default=D.max_grad_norm)
    ap.add_argument("--eval-every", type=int, default=D.eval_every)
    ap.add_argument("--eval-n", type=int, default=D.eval_n)
    ap.add_argument("--val-size", type=int, default=D.val_size)
    ap.add_argument("--split-seed", type=int, default=D.split_seed)
    ap.add_argument("--seed", type=int, default=D.seed)
    return ap.parse_args()


if __name__ == "__main__":
    run(RFTConfig(**vars(parse_args())))
