"""Run configurations for the training scripts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GRPOConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    name: str = "grpo_s0"
    steps: int = 100
    prompts_per_step: int = 4
    group_size: int = 8
    max_tokens: int = 512
    temp: float = 0.8
    lr: float = 3e-6
    beta: float = 0.05
    rank: int = 8
    scale: float = 20.0
    max_grad_norm: float = 1.0
    reward: str = "correct"
    seed: int = 0
    split_seed: int = 0
    data_seed: int | None = None
    val_size: int = 200
    eval_every: int = 25
    eval_n: int = 100
    save_every: int = 50
    max_batch_seqs: int = 256


@dataclass(frozen=True)
class RFTConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    name: str = "rft_s0"
    phase: str = "all"
    prompts: int = 4800
    group_size: int = 8
    temp: float = 0.8
    max_tokens: int = 512
    prompts_per_call: int = 32
    max_batch_seqs: int = 256
    resample: bool = False
    max_per_prompt: int = 4
    lr: float = 1e-5
    batch_size: int = 32
    epochs: int = 1
    rank: int = 8
    scale: float = 20.0
    max_grad_norm: float = 1.0
    eval_every: int = 100
    eval_n: int = 500
    val_size: int = 500
    split_seed: int = 0
    seed: int = 0
