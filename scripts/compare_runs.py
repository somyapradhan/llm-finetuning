"""Paired comparison of two evaluation runs scored on the same problems."""

import argparse
import json
from pathlib import Path

import numpy as np

from rlft.stats import bootstrap_ci, load_correct, mcnemar_exact


def compare(base_dir, other_dir, key):
    a, b = load_correct(base_dir, key), load_correct(other_dir, key)
    if set(a) != set(b):
        raise SystemExit(
            f"problem sets differ: {len(a)} vs {len(b)} problems "
            f"({len(set(a) & set(b))} in common). Compare runs on the same data."
        )
    idx = sorted(a)
    x = np.array([a[i] for i in idx], dtype=float)
    y = np.array([b[i] for i in idx], dtype=float)
    n = len(idx)
    improved = int(((x == 0) & (y == 1)).sum())
    worsened = int(((x == 1) & (y == 0)).sum())
    delta = y.mean() - x.mean()
    lo, hi = bootstrap_ci(y - x)
    p = mcnemar_exact(improved, worsened)

    print(f"--- {key} ---")
    print(f"problems            : {n}")
    print(f"baseline accuracy   : {x.mean():.4f}   ({int(x.sum())}/{n})")
    print(f"other accuracy      : {y.mean():.4f}   ({int(y.sum())}/{n})")
    print(
        f"difference          : {delta * 100:+.2f} points   "
        f"95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}]"
    )
    print(
        f"fixed / broken      : {improved} problems fixed, {worsened} broken   "
        f"(exact McNemar p = {p:.4f})"
    )
    verdict = "significant at 5%" if p < 0.05 else "NOT significant at 5%"
    print(f"verdict             : {verdict}\n")
    return {
        "key": key,
        "n": n,
        "baseline": x.mean(),
        "other": y.mean(),
        "delta": delta,
        "ci95": [lo, hi],
        "fixed": improved,
        "broken": worsened,
        "p_mcnemar": p,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline")
    ap.add_argument("other")
    ap.add_argument("--metric", choices=["strict", "lenient", "both"], default="both")
    args = ap.parse_args()
    keys = {
        "strict": ["strict_correct"],
        "lenient": ["lenient_correct"],
        "both": ["strict_correct", "lenient_correct"],
    }[args.metric]
    print(f"baseline: {args.baseline}\nother   : {args.other}\n")
    results = [compare(args.baseline, args.other, k) for k in keys]
    out = Path(args.other) / "comparison.json"
    out.write_text(
        json.dumps({"baseline": args.baseline, "results": results}, indent=2, default=float)
    )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
