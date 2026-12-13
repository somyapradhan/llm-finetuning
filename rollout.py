"""Batched rollouts for MLX models (Qwen2-style architectures).

Samples G completions for each of P prompts in ONE batched decode:

  1. left-pad the P prompts and prefill them once (batch = P) into a
     BatchKVCache, so the prompt is processed P times, not P*G times
  2. repeat each prompt's cache G times -> a batch of P*G sequences
  3. decode token by token with a shared KV cache; every so often, drop the
     sequences that already finished so they stop costing compute

Only the LAST position goes through the LM head. Full-sequence logits would be
batch x length x vocab (152k for Qwen), which is tens of GB at this batch size.
"""
import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache


def get_eos_ids(tokenizer):
    ids = getattr(tokenizer, "eos_token_ids", None)
    if ids is None:
        ids = {tokenizer.eos_token_id}
    return set(ids)


def _last_logits(model, h):
    """LM-head projection of the last position only. h: (B, L, D) -> (B, V)."""
    h = h[:, -1, :]
    if getattr(model.args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def _sample_chunk(model, prompts, G, max_tokens, temp, eos_ids, return_logprobs):
    P = len(prompts)
    B = P * G

    # --- 1. left-pad and prefill the P distinct prompts once ---
    Lmax = max(len(p) for p in prompts)
    pad = [Lmax - len(p) for p in prompts]
    x = mx.array([[0] * d + list(p) for p, d in zip(prompts, pad)])
    cache = [BatchKVCache(pad) for _ in model.layers]
    logits = _last_logits(model, model.model(x, cache=cache)).astype(mx.float32)

    # --- 2. expand every prompt's cache G times: rows are [p0 x G, p1 x G, ...] ---
    for c in cache:
        k, v, off, lpad, idx = c.state
        c.state = (mx.repeat(k[..., :idx, :], G, axis=0),
                   mx.repeat(v[..., :idx, :], G, axis=0),
                   mx.repeat(off, G, axis=0),
                   mx.repeat(lpad, G, axis=0), idx)
    logits = mx.repeat(logits, G, axis=0)                      # (B, V)

    # --- 3. decode ---
    out = [[] for _ in range(B)]
    lps = [[] for _ in range(B)]
    done = [False] * B
    rows = list(range(B))          # sequence id held by each current batch row
    for n in range(max_tokens):
        if temp > 0:
            scaled = logits / temp
            tok = mx.random.categorical(scaled)
        else:
            scaled = logits
            tok = mx.argmax(logits, axis=-1)
        if return_logprobs:
            lp = (mx.take_along_axis(scaled, tok[:, None], axis=-1).squeeze(-1)
                  - mx.logsumexp(scaled, axis=-1))
            mx.eval(tok, lp)
            lp = lp.tolist()
        else:
            mx.eval(tok)
        toks = tok.tolist()
        for j, sid in enumerate(rows):
            if not done[sid]:
                out[sid].append(toks[j])
                if return_logprobs:
                    lps[sid].append(lp[j])
                if toks[j] in eos_ids:
                    done[sid] = True
        alive = [j for j, sid in enumerate(rows) if not done[sid]]
        if not alive or n == max_tokens - 1:
            break
        # drop finished rows once a quarter of the batch is dead (filtering
        # copies the cache, so doing it every step would cost more than it saves)
        if len(alive) <= 0.75 * len(rows):
            keep = mx.array(alive)
            for c in cache:
                c.filter(keep)
            tok = tok[keep]
            rows = [rows[j] for j in alive]
        logits = _last_logits(model, model.model(tok[:, None], cache=cache)).astype(mx.float32)

    truncated = [not d for d in done]      # never emitted EOS within max_tokens
    comps = [[out[p * G + g] for g in range(G)] for p in range(P)]
    truncs = [[truncated[p * G + g] for g in range(G)] for p in range(P)]
    lp_out = [[lps[p * G + g] for g in range(G)] for p in range(P)]
    return comps, truncs, lp_out


def sample_batch(model, prompts, G, max_tokens, temp, eos_ids,
                 return_logprobs=False, max_batch_seqs=256):
    """Sample G completions for each prompt (token-id lists).

    temp > 0 samples from softmax(logits / temp); temp == 0 is greedy.
    Returns (completions, truncated) as nested lists indexed [prompt][sample],
    plus per-token logprobs (at `temp`) when return_logprobs=True.
    Each completion includes its EOS token if one was emitted. Prompts are
    processed in chunks of at most `max_batch_seqs` sequences to bound memory.
    """
    per = max(1, max_batch_seqs // G)
    comps, truncs, lps = [], [], []
    for i in range(0, len(prompts), per):
        c, t, l = _sample_chunk(model, prompts[i:i + per], G, max_tokens, temp,
                                eos_ids, return_logprobs)
        comps += c; truncs += t; lps += l
    return (comps, truncs, lps) if return_logprobs else (comps, truncs)
