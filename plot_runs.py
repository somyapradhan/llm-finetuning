"""Plot and summarise GRPO training runs from runs/<name>/metrics.jsonl.

    pip install matplotlib
    python plot_runs.py grpo_s0                    # one run
    python plot_runs.py grpo_s0 grpo_s1 grpo_s2    # overlay several (seeds / ablations)
    python plot_runs.py grpo_s0 --smooth 20

Safe to run while training is still in progress (the log is flushed every step).
Writes runs/plots/<names>.png and prints a text summary.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_run(name):
    """Return (step_records, eval_records) from the LAST training session in the log."""
    path = Path("runs") / name / "metrics.jsonl"
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    # The log is opened in append mode, so reusing a run name stacks sessions.
    # A new session is detected when the step counter goes backwards.
    start, last = 0, -1
    for i, r in enumerate(recs):
        if r["step"] < last or (r["step"] == 0 and i > 0 and last > 0):
            start = i
        last = r["step"]
    if start:
        print(f"[{name}] log holds several sessions; using the last one "
              f"(records {start}..{len(recs) - 1}). Use a fresh --name to avoid this.")
    recs = recs[start:]
    steps = [r for r in recs if "reward_mean" in r]
    evals = [r for r in recs if "val_acc" in r]
    return steps, evals


def rolling(y, w):
    y = np.asarray(y, dtype=float)
    return np.array([y[max(0, i - w + 1): i + 1].mean() for i in range(len(y))])


def series(steps, key):
    return np.array([r["step"] for r in steps]), np.array([r[key] for r in steps], dtype=float)


def summarize(name, steps, evals):
    print(f"\n=== {name} ===")
    if not steps:
        print("no training steps logged yet"); return
    k = min(10, len(steps))
    first, last = steps[:k], steps[-k:]
    mean = lambda rs, key: float(np.mean([r[key] for r in rs]))
    print(f"steps logged           : {steps[-1]['step']}")
    print(f"reward (first/last {k:>2}) : {mean(first, 'reward_mean'):.3f} -> {mean(last, 'reward_mean'):.3f}")
    print(f"response len (f/l)     : {mean(first, 'resp_len_mean'):.0f} -> {mean(last, 'resp_len_mean'):.0f} tokens")
    print(f"truncated frac (f/l)   : {mean(first, 'truncated_frac'):.2f} -> {mean(last, 'truncated_frac'):.2f}")
    print(f"zero-variance groups   : {mean(steps, 'zero_var_group_frac'):.2f} (mean over run)")
    print(f"KL (last {k})           : {mean(last, 'kl'):.4f}   max seen: {max(r['kl'] for r in steps):.4f}")
    print(f"grad norm (mean)       : {mean(steps, 'grad_norm'):.2f}   (clipped above max-grad-norm)")
    print(f"time per step (mean)   : {mean(steps, 't_step_s'):.1f}s "
          f"(gen {mean(steps, 't_gen_s'):.1f}s, train {mean(steps, 't_train_s'):.1f}s)")
    if evals:
        print("val acc by step        : " + ", ".join(f"{e['step']}:{e['val_acc']:.3f}" for e in evals))
        print(f"val acc change         : {evals[0]['val_acc']:.3f} -> {evals[-1]['val_acc']:.3f} "
              f"(on {'~100'} held-out train problems, so +/-5 points is noise)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names under runs/")
    ap.add_argument("--smooth", type=int, default=10, help="rolling-mean window in steps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = {n: load_run(n) for n in args.runs}
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    (ax_r, ax_v, ax_z), (ax_k, ax_g, ax_l) = axes
    ax_t = ax_l.twinx()

    for i, (name, (steps, evals)) in enumerate(data.items()):
        c = colors[i % len(colors)]
        if steps:
            x, y = series(steps, "reward_mean")
            ax_r.plot(x, y, color=c, alpha=0.2)
            ax_r.plot(x, rolling(y, args.smooth), color=c, label=name)

            x, y = series(steps, "zero_var_group_frac")
            ax_z.plot(x, rolling(y, args.smooth), color=c, label=name)

            x, y = series(steps, "kl")
            ax_k.plot(x, rolling(y, args.smooth), color=c, label=name)

            x, y = series(steps, "grad_norm")
            ax_g.plot(x, y, color=c, alpha=0.25)
            ax_g.plot(x, rolling(y, args.smooth), color=c, label=name)

            x, y = series(steps, "resp_len_mean")
            ax_l.plot(x, rolling(y, args.smooth), color=c, label=f"{name} length")
            x, y = series(steps, "truncated_frac")
            ax_t.plot(x, rolling(y, args.smooth), color=c, linestyle="--", label=f"{name} truncated")
        if evals:
            ax_v.plot([e["step"] for e in evals], [e["val_acc"] for e in evals],
                      color=c, marker="o", label=name)

    ax_r.set_title("Mean training reward (faint = raw, line = rolling mean)")
    ax_v.set_title("Validation accuracy (held-out TRAIN problems, greedy)")
    ax_z.set_title("Fraction of zero-variance groups (wasted generation)")
    ax_k.set_title("KL to reference model")
    ax_g.set_title("Gradient norm before clipping")
    ax_l.set_title("Response length (solid) / truncated fraction (dashed)")
    ax_l.set_ylabel("tokens"); ax_t.set_ylabel("fraction truncated"); ax_t.set_ylim(0, 1)
    ax_z.set_ylim(0, 1)
    ax_v.set_ylim(0, 1)
    for ax in (ax_r, ax_v, ax_z, ax_k, ax_g, ax_l):
        ax.set_xlabel("step"); ax.grid(alpha=0.3)
    for ax in (ax_r, ax_v, ax_z, ax_k, ax_g):
        ax.legend(fontsize=8)
    h1, l1 = ax_l.get_legend_handles_labels(); h2, l2 = ax_t.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, fontsize=7)

    fig.suptitle(f"GRPO runs: {', '.join(args.runs)}  (rolling window = {args.smooth} steps)")
    fig.tight_layout()
    out = Path(args.out) if args.out else Path("runs/plots") / ("_".join(args.runs) + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved plot -> {out}")

    for name, (steps, evals) in data.items():
        summarize(name, steps, evals)


if __name__ == "__main__":
    main()
