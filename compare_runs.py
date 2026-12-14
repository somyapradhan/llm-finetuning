"""Paired comparison of two evaluation runs scored on the SAME problems.

    python compare_runs.py runs/base_batched runs/v2_p32_s0/eval
    python compare_runs.py runs/base_batched runs/v2_p32_s0/eval --metric strict

Both folders must contain the samples.jsonl written by eval_gsm8k.py, and both
runs must use the same decoding mode (e.g. both --batch-size 64).

Why paired: the two models answer the same questions, so what matters is on
which questions they DISAGREE. An exact McNemar test looks only at those,
and a bootstrap over problems gives a confidence interval for the accuracy
difference. This is much sharper than comparing two percentages with their
separate error bars.
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np


def load_correct(run_dir, key):
    rows = [json.loads(l) for l in (Path(run_dir) / "samples.jsonl").read_text().splitlines() if l.strip()]
    return {r["idx"]: bool(r[key]) for r in rows}


def mcnemar_exact(n_improved, n_worsened):
    """Two-sided exact binomial test on the discordant pairs."""
    n = n_improved + n_worsened
    if n == 0:
        return 1.0
    k = min(n_improved, n_worsened)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(base_dir, other_dir, key, n_boot=10000, seed=0):
    a, b = load_correct(base_dir, key), load_correct(other_dir, key)
    if set(a) != set(b):
        raise SystemExit(f"problem sets differ: {len(a)} vs {len(b)} problems "
                         f"({len(set(a) & set(b))} in common). Compare runs on the same data.")
    idx = sorted(a)
    x = np.array([a[i] for i in idx], dtype=float)
    y = np.array([b[i] for i in idx], dtype=float)
    n = len(idx)
    improved = int(((x == 0) & (y == 1)).sum())
    worsened = int(((x == 1) & (y == 0)).sum())
    delta = y.mean() - x.mean()

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    d = y - x
    for t in range(n_boot):
        boots[t] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = mcnemar_exact(improved, worsened)

    print(f"--- {key} ---")
    print(f"problems            : {n}")
    print(f"baseline accuracy   : {x.mean():.4f}   ({int(x.sum())}/{n})")
    print(f"other accuracy      : {y.mean():.4f}   ({int(y.sum())}/{n})")
    print(f"difference          : {delta * 100:+.2f} points   95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}]")
    print(f"fixed / broken      : {improved} problems fixed, {worsened} broken   (exact McNemar p = {p:.4f})")
    verdict = ("significant at 5%" if p < 0.05 else "NOT significant at 5%")
    print(f"verdict             : {verdict}\n")
    return {"key": key, "n": n, "baseline": x.mean(), "other": y.mean(), "delta": delta,
            "ci95": [lo, hi], "fixed": improved, "broken": worsened, "p_mcnemar": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("other")
    ap.add_argument("--metric", choices=["strict", "lenient", "both"], default="both")
    args = ap.parse_args()
    keys = {"strict": ["strict_correct"], "lenient": ["lenient_correct"],
            "both": ["strict_correct", "lenient_correct"]}[args.metric]
    print(f"baseline: {args.baseline}\nother   : {args.other}\n")
    results = [compare(args.baseline, args.other, k) for k in keys]
    out = Path(args.other) / "comparison.json"
    out.write_text(json.dumps({"baseline": args.baseline, "results": results}, indent=2, default=float))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
