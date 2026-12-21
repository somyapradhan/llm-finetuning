"""Log-probabilities and training losses."""

import mlx.core as mx


def completion_logprobs(model, prompt_ids, completion_ids, temp):
    """Log-probability of each completion token, at sampling temperature `temp`."""
    n_prompt = len(prompt_ids)
    ids = mx.array(prompt_ids + completion_ids)[None]
    logits = model(ids[:, :-1])
    # logits[j] predicts ids[j + 1], so completion tokens start at n_prompt - 1.
    logits = logits[0, n_prompt - 1 :, :].astype(mx.float32) / temp
    targets = ids[0, n_prompt:]
    chosen = mx.take_along_axis(logits, targets[:, None], axis=-1).squeeze(-1)
    return chosen - mx.logsumexp(logits, axis=-1)


def grpo_loss(model, prompt_ids, completion_ids, adv, ref_lp, beta, temp, weight):
    """Policy-gradient loss with a k3 KL penalty to the reference model."""
    lp = completion_logprobs(model, prompt_ids, completion_ids, temp)
    d = ref_lp - lp
    kl = mx.exp(d) - d - 1.0
    loss = -(adv * lp.mean()) + beta * kl.mean()
    return loss * weight, kl.mean()


def sft_loss(model, prompt_ids, completion_ids, weight):
    lp = completion_logprobs(model, prompt_ids, completion_ids, 1.0)
    return -lp.mean() * weight
