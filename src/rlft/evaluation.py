"""Decoding helpers and greedy evaluation on held-out problems."""

from rlft.answers import build_prompt, extract_strict, gold_answer, is_correct
from rlft.rollout import sample_batch


def strip_eos(ids, eos_ids):
    return [t for t in ids if t not in eos_ids]


def decode(tokenizer, ids, eos_ids):
    return tokenizer.decode(strip_eos(ids, eos_ids))


def greedy_eval(model, tokenizer, examples, max_tokens, eos_ids, chunk=50):
    """Greedy accuracy and mean completion length, decoded `chunk` problems at a time."""
    correct, tokens = 0, 0
    for i in range(0, len(examples), chunk):
        batch = examples[i : i + chunk]
        prompts = [tokenizer.encode(build_prompt(tokenizer, ex["question"])) for ex in batch]
        comps, _ = sample_batch(model, prompts, 1, max_tokens, 0.0, eos_ids)
        for ex, group in zip(batch, comps):
            ids = group[0]
            text = decode(tokenizer, ids, eos_ids)
            correct += is_correct(extract_strict(text), gold_answer(ex["answer"]))
            tokens += len(ids)
    return correct / len(examples), tokens / len(examples)
