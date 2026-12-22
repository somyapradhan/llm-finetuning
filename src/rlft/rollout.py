"""Batched sampling for Qwen2-style MLX models."""

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

# Drop finished sequences once this fraction of the batch (or less) is still running.
COMPACT_BELOW = 0.75


def _last_logits(model, h):
    """Project only the last position through the LM head; (B, L, D) -> (B, V)."""
    h = h[:, -1, :]
    if getattr(model.args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def _prefill(model, prompts, G):
    """Prefill the distinct prompts once, then repeat each prompt's cache G times."""
    max_len = max(len(p) for p in prompts)
    pad = [max_len - len(p) for p in prompts]
    x = mx.array([[0] * d + list(p) for p, d in zip(prompts, pad)])
    cache = [BatchKVCache(pad) for _ in model.layers]
    logits = _last_logits(model, model.model(x, cache=cache)).astype(mx.float32)

    for c in cache:
        k, v, off, left_pad, idx = c.state
        c.state = (
            mx.repeat(k[..., :idx, :], G, axis=0),
            mx.repeat(v[..., :idx, :], G, axis=0),
            mx.repeat(off, G, axis=0),
            mx.repeat(left_pad, G, axis=0),
            idx,
        )
    return cache, mx.repeat(logits, G, axis=0)


def _sample_chunk(model, prompts, G, max_tokens, temp, eos_ids, return_logprobs):
    P = len(prompts)
    B = P * G
    cache, logits = _prefill(model, prompts, G)

    out = [[] for _ in range(B)]
    lps = [[] for _ in range(B)]
    done = [False] * B
    rows = list(range(B))  # sequence held by each current batch row
    for n in range(max_tokens):
        if temp > 0:
            scaled = logits / temp
            tok = mx.random.categorical(scaled)
        else:
            scaled = logits
            tok = mx.argmax(logits, axis=-1)
        if return_logprobs:
            lp = mx.take_along_axis(scaled, tok[:, None], axis=-1).squeeze(-1) - mx.logsumexp(
                scaled, axis=-1
            )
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
        # Filtering copies the cache, so only do it once enough rows have finished.
        if len(alive) <= COMPACT_BELOW * len(rows):
            keep = mx.array(alive)
            for c in cache:
                c.filter(keep)
            tok = tok[keep]
            rows = [rows[j] for j in alive]
        logits = _last_logits(model, model.model(tok[:, None], cache=cache)).astype(mx.float32)

    truncated = [not d for d in done]
    comps = [[out[p * G + g] for g in range(G)] for p in range(P)]
    truncs = [[truncated[p * G + g] for g in range(G)] for p in range(P)]
    logprobs = [[lps[p * G + g] for g in range(G)] for p in range(P)]
    return comps, truncs, logprobs


def sample_batch(
    model, prompts, G, max_tokens, temp, eos_ids, return_logprobs=False, max_batch_seqs=256
):
    """Sample G completions for each prompt (lists of token ids).

    temp == 0 decodes greedily. Returns (completions, truncated) indexed
    [prompt][sample], plus per-token log-probs when return_logprobs is set.
    Each completion includes its EOS token if one was emitted. Prompts are
    processed in chunks of at most `max_batch_seqs` sequences to bound memory.
    """
    per_chunk = max(1, max_batch_seqs // G)
    comps, truncs, lps = [], [], []
    for i in range(0, len(prompts), per_chunk):
        c, t, lp = _sample_chunk(
            model, prompts[i : i + per_chunk], G, max_tokens, temp, eos_ids, return_logprobs
        )
        comps += c
        truncs += t
        lps += lp
    return (comps, truncs, lps) if return_logprobs else (comps, truncs)
