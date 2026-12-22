"""Build the results table and figure from the saved test-set evaluations."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rlft.stats import bootstrap_ci, load_correct, mcnemar_exact, wilson  # noqa: E402

BASELINE = ("Baseline: Qwen2.5-0.5B-Instruct", "runs/base_batched")
ARMS = [
    ("GRPO, seed 0", "runs/grpo_v2_p32_s0/eval", "grpo"),
    ("GRPO, seed 1", "runs/grpo_v2_p32_s1/eval", "grpo"),
    ("GRPO, seed 2", "runs/grpo_v2_p32_s2/eval", "grpo"),
    ("GRPO + format bonus (ablation)", "runs/abl_correct_format_s0/eval", "abl"),
    ("RFT, lr 3e-6", "runs/rft_lr3e-6_s0/eval", "rft"),
    ("RFT, lr 1e-5", "runs/rft_s0/eval", "rft"),
    ("RFT, lr 3e-5", "runs/rft_lr3e-5_s0/eval", "rft"),
]
COLORS = {"base": "#888888", "grpo": "#1f77b4", "abl": "#7fb2e5", "rft": "#ff7f0e"}
KEY = "strict_correct"


def build_rows():
    base_name, base_dir = BASELINE
    base = load_correct(base_dir, KEY)
    idx = sorted(base)
    x = np.array([base[i] for i in idx], dtype=float)
    n = len(idx)

    rows = [
        {
            "label": base_name,
            "group": "base",
            "n": n,
            "correct": int(x.sum()),
            "acc": x.mean(),
            "acc_ci": wilson(int(x.sum()), n),
        }
    ]
    for label, run_dir, group in ARMS:
        if not (Path(run_dir) / "samples.jsonl").exists():
            print(f"skipping {label}: {run_dir} not found")
            continue
        other = load_correct(run_dir, KEY)
        if set(other) != set(base):
            raise SystemExit(f"{label}: problem set differs from the baseline")
        y = np.array([other[i] for i in idx], dtype=float)
        fixed = int(((x == 0) & (y == 1)).sum())
        broken = int(((x == 1) & (y == 0)).sum())
        rows.append(
            {
                "label": label,
                "group": group,
                "n": n,
                "correct": int(y.sum()),
                "acc": y.mean(),
                "acc_ci": wilson(int(y.sum()), n),
                "delta": (y - x).mean(),
                "delta_ci": bootstrap_ci(y - x),
                "fixed": fixed,
                "broken": broken,
                "p": mcnemar_exact(fixed, broken),
            }
        )
    return rows


def seed_summary(rows):
    accs = [r["acc"] for r in rows if r["label"].startswith("GRPO, seed")]
    if len(accs) < 2:
        return {}
    return {
        "grpo_mean": float(np.mean(accs)),
        "grpo_sd": float(np.std(accs, ddof=1)),
        "grpo_gain": float(np.mean(accs) - rows[0]["acc"]),
        "grpo_seeds": len(accs),
    }


def markdown_table(rows, summary):
    lines = [
        "| Run | Test accuracy (strict) | 95% CI | Gain vs baseline | 95% CI of gain "
        "| fixed / broken | McNemar p |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ci = f"[{r['acc_ci'][0] * 100:.1f}, {r['acc_ci'][1] * 100:.1f}]"
        if "delta" in r:
            gain = f"{r['delta'] * 100:+.2f}"
            gain_ci = f"[{r['delta_ci'][0] * 100:+.2f}, {r['delta_ci'][1] * 100:+.2f}]"
            changed = f"{r['fixed']} / {r['broken']}"
            p = "<0.0001" if r["p"] < 1e-4 else f"{r['p']:.4f}"
        else:
            gain = gain_ci = changed = p = "n/a"
        lines.append(
            f"| {r['label']} | {r['acc'] * 100:.2f}% ({r['correct']}/{r['n']}) | {ci} "
            f"| {gain} | {gain_ci} | {changed} | {p} |"
        )
    if summary:
        mean_acc = f"**{summary['grpo_mean'] * 100:.2f}% ± {summary['grpo_sd'] * 100:.2f}**"
        gain = f"**{summary['grpo_gain'] * 100:+.2f}**"
        label = f"**GRPO, mean of {summary['grpo_seeds']} seeds**"
        lines.append(f"| {label} | {mean_acc} (sample SD) | | {gain} | | | |")
    return lines


def error_bars(value, ci):
    return [[value * 100 - ci[0] * 100], [ci[1] * 100 - value * 100]]


def plot_results(rows):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, max(4, 0.55 * len(rows) + 1.5)), sharey=True)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        c = COLORS[r["group"]]
        a1.errorbar(
            r["acc"] * 100,
            y,
            xerr=error_bars(r["acc"], r["acc_ci"]),
            fmt="o",
            color=c,
            capsize=3,
            lw=1.5,
            ms=7,
        )
        a1.text(59.6, y, f"{r['acc'] * 100:.1f}%", va="center", ha="right", fontsize=9)
        if "delta" in r:
            a2.errorbar(
                r["delta"] * 100,
                y,
                xerr=error_bars(r["delta"], r["delta_ci"]),
                fmt="o",
                color=c,
                capsize=3,
                lw=1.5,
                ms=7,
            )
    a1.set_yticks(ys)
    a1.set_yticklabels([r["label"] for r in rows])
    a1.axvline(rows[0]["acc"] * 100, color="gray", ls="--", lw=1)
    a1.set_xlim(42, 60)
    a1.set_xlabel("GSM8K test accuracy, strict (%), 95% Wilson CI")
    a1.set_title("Accuracy (1,319 test problems)")
    a2.axvline(0, color="gray", ls="--", lw=1)
    a2.set_xlabel("gain over baseline (points), paired bootstrap 95% CI")
    a2.set_title("Paired gain vs baseline")
    for a in (a1, a2):
        a.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def main():
    rows = build_rows()
    summary = seed_summary(rows)
    lines = markdown_table(rows, summary)

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "results.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=2, default=float)
    )
    print("\n".join(lines))

    Path("figures").mkdir(exist_ok=True)
    plot_results(rows).savefig("figures/results.png", dpi=150)
    print("\nsaved results/results.md, results/results.json, figures/results.png")


if __name__ == "__main__":
    main()
