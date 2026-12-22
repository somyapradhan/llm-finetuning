"""Statistics for comparing evaluation runs on the same problems."""

import json
from math import comb
from pathlib import Path

import numpy as np


def load_correct(run_dir, key):
    """Map problem index -> correctness from an evaluation run's samples.jsonl."""
    lines = (Path(run_dir) / "samples.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return {r["idx"]: bool(r[key]) for r in rows}


def mcnemar_exact(n_improved, n_worsened):
    """Two-sided exact binomial test on the problems where two runs disagree."""
    n = n_improved + n_worsened
    if n == 0:
        return 1.0
    k = min(n_improved, n_worsened)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def bootstrap_ci(diff, n_boot=10000, seed=0):
    """95% bootstrap interval for the mean of per-problem differences."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot)
    for t in range(n_boot):
        means[t] = diff[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return lo, hi


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion."""
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half
