"""Model loading, LoRA setup and adapter saving."""

import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers


def load_model(name, adapter_path=None):
    return load(name, adapter_path=adapter_path)


def get_eos_ids(tokenizer):
    ids = getattr(tokenizer, "eos_token_ids", None)
    if ids is None:
        ids = {tokenizer.eos_token_id}
    return set(ids)


def clear_cache():
    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if fn:
        fn()


def attach_lora(model, rank, scale):
    """Freeze the model and add LoRA to every layer. Returns (num_layers, lora_params)."""
    num_layers = len(model.layers)
    lora_params = {"rank": rank, "scale": scale, "dropout": 0.0}
    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_params)
    return num_layers, lora_params


def count_trainable(model):
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


def save_adapter(model, out_dir, num_layers, lora_params):
    """Write an adapter that mlx_lm.load(adapter_path=...) can read."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(out_dir / "adapters.safetensors"),
        dict(tree_flatten(model.trainable_parameters())),
    )
    config = {"fine_tune_type": "lora", "num_layers": num_layers, "lora_parameters": lora_params}
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2))
