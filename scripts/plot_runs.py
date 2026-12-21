"""Plot and summarise GRPO training runs from runs/<name>/metrics.jsonl."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_run(name):
    """Return (step records, eval records) from the last training session in the log."""
    path = Path("runs") / name / "metrics.jsonl"
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # The log is opened in append mode, so a reused run name stacks sessions;
    # a new session starts wherever the step counter goes backwards.
    start, last = 0, -1
    for i, r in enumerate(recs):
        if r["step"] < last or (r["step"] == 0 and i > 0 and last > 0):
            start = i
        last = r["step"]
    if start:
        print(
            f"[{name}] log holds several sessions; using the last one "
            f"(records {start}..{len(recs) - 1}). Use a fresh --name to avoid this."
        )
    recs = recs[start:]
    steps = [r for r in recs if "reward_mean" in r]
    evals = [r for r in recs if "val_acc" in r]
    return steps, evals


def rolling(y, window):
    y = np.asarray(y, dtype=float)
    return np.array([y[max(0, i - window + 1) : i + 1].mean() for i in range(len(y))])


def series(steps, key):
    return np.array([r["step"] for r in steps]), np.array([r[key] for r in steps], dtype=float)


def summarize(name, steps, evals):
    print(f"\n=== {name} ===")
    if not steps:
        print("no training steps logged yet")
        return
    k = min(10, len(steps))
    first, last = steps[:k], steps[-k:]

    def mean(rows, key):
        return float(np.mean([r[key] for r in rows]))

    def change(key, fmt):
        return f"{mean(first, key):{fmt}} -> {mean(last, key):{fmt}}"

    print(f"steps logged           : {steps[-1]['step']}")
    print(f"reward (first/last {k:>2}) : {change('reward_mean', '.3f')}")
    print(f"response len (f/l)     : {change('resp_len_mean', '.0f')} tokens")
    print(f"truncated frac (f/l)   : {change('truncated_frac', '.2f')}")
    print(f"zero-variance groups   : {mean(steps, 'zero_var_group_frac'):.2f} (mean over run)")
    max_kl = max(r["kl"] for r in steps)
    print(f"KL (last {k})           : {mean(last, 'kl'):.4f}   max seen: {max_kl:.4f}")
    print(
        f"grad norm (mean)       : {mean(steps, 'grad_norm'):.2f}   (clipped above max-grad-norm)"
    )
    print(
        f"time per step (mean)   : {mean(steps, 't_step_s'):.1f}s "
        f"(gen {mean(steps, 't_gen_s'):.1f}s, train {mean(steps, 't_train_s'):.1f}s)"
    )
    if evals:
        print(
            "val acc by step        : "
            + ", ".join(f"{e['step']}:{e['val_acc']:.3f}" for e in evals)
        )
        print(
            f"val acc change         : {evals[0]['val_acc']:.3f} -> {evals[-1]['val_acc']:.3f} "
            "(on ~100 held-out train problems, so +/-5 points is noise)"
        )


def plot(data, window, title_runs):
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    (ax_r, ax_v, ax_z), (ax_k, ax_g, ax_l) = axes
    ax_t = ax_l.twinx()

    for i, (name, (steps, evals)) in enumerate(data.items()):
        c = colors[i % len(colors)]
        if steps:
            x, y = series(steps, "reward_mean")
            ax_r.plot(x, y, color=c, alpha=0.2)
            ax_r.plot(x, rolling(y, window), color=c, label=name)

            x, y = series(steps, "zero_var_group_frac")
            ax_z.plot(x, rolling(y, window), color=c, label=name)

            x, y = series(steps, "kl")
            ax_k.plot(x, rolling(y, window), color=c, label=name)

            x, y = series(steps, "grad_norm")
            ax_g.plot(x, y, color=c, alpha=0.25)
            ax_g.plot(x, rolling(y, window), color=c, label=name)

            x, y = series(steps, "resp_len_mean")
            ax_l.plot(x, rolling(y, window), color=c, label=f"{name} length")
            x, y = series(steps, "truncated_frac")
            ax_t.plot(x, rolling(y, window), color=c, linestyle="--", label=f"{name} truncated")
        if evals:
            ax_v.plot(
                [e["step"] for e in evals],
                [e["val_acc"] for e in evals],
                color=c,
                marker="o",
                label=name,
            )

    ax_r.set_title("Mean training reward (faint = raw, line = rolling mean)")
    ax_v.set_title("Validation accuracy (held-out TRAIN problems, greedy)")
    ax_z.set_title("Fraction of zero-variance groups (wasted generation)")
    ax_k.set_title("KL to reference model")
    ax_g.set_title("Gradient norm before clipping")
    ax_l.set_title("Response length (solid) / truncated fraction (dashed)")
    ax_l.set_ylabel("tokens")
    ax_t.set_ylabel("fraction truncated")
    ax_t.set_ylim(0, 1)
    ax_z.set_ylim(0, 1)
    ax_v.set_ylim(0, 1)
    for ax in (ax_r, ax_v, ax_z, ax_k, ax_g, ax_l):
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    for ax in (ax_r, ax_v, ax_z, ax_k, ax_g):
        ax.legend(fontsize=8)
    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_t.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, fontsize=7)

    fig.suptitle(f"GRPO runs: {title_runs}  (rolling window = {window} steps)")
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="run names under runs/")
    ap.add_argument("--smooth", type=int, default=10, help="rolling-mean window in steps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = {name: load_run(name) for name in args.runs}
    fig = plot(data, args.smooth, ", ".join(args.runs))
    out = Path(args.out) if args.out else Path("runs/plots") / ("_".join(args.runs) + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved plot -> {out}")

    for name, (steps, evals) in data.items():
        summarize(name, steps, evals)


if __name__ == "__main__":
    main()
