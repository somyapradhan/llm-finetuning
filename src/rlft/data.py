"""GSM8K loading and the train/validation split."""

from datasets import load_dataset


def load_gsm8k(split):
    return load_dataset("openai/gsm8k", "main", split=split)


def split_train_val(split_seed, val_size, data_seed=None):
    """Hold out the first `val_size` shuffled training problems for validation.

    `data_seed` optionally reshuffles the remaining training problems.
    """
    data = load_gsm8k("train").shuffle(seed=split_seed)
    val = data.select(range(val_size))
    train = data.select(range(val_size, len(data)))
    if data_seed is not None:
        train = train.shuffle(seed=data_seed)
    return train, val
