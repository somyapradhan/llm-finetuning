import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_runs import load_correct, mcnemar_exact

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


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    base_name, base_dir = BASELINE
    base = load_correct(base_dir, KEY)
    idx = sorted(base)
    x = np.array([base[i] for i in idx], dtype=float)
    n = len(idx)
    rng = np.random.default_rng(0)
    boot_idx = [rng.integers(0, n, n) for _ in range(10000)]

    rows = [{"label": base_name, "group": "base", "n": n, "correct": int(x.sum()),
             "acc": x.mean(), "acc_ci": wilson(int(x.sum()), n)}]
    for label, d, group in ARMS:
        if not (Path(d) / "samples.jsonl").exists():
            print(f"skipping {label}: {d} not found")
            continue
        o = load_correct(d, KEY)
        if set(o) != set(base):
            raise SystemExit(f"{label}: problem set differs from the baseline")
        y = np.array([o[i] for i in idx], dtype=float)
        diff = y - x
        lo, hi = np.percentile([diff[b].mean() for b in boot_idx], [2.5, 97.5])
        fixed = int(((x == 0) & (y == 1)).sum())
        broken = int(((x == 1) & (y == 0)).sum())
        rows.append({"label": label, "group": group, "n": n, "correct": int(y.sum()),
                     "acc": y.mean(), "acc_ci": wilson(int(y.sum()), n),
                     "delta": diff.mean(), "delta_ci": (lo, hi),
                     "fixed": fixed, "broken": broken, "p": mcnemar_exact(fixed, broken)})

    grpo = [r["acc"] for r in rows if r["label"].startswith("GRPO, seed")]
    summary = {}
    if len(grpo) >= 2:
        summary = {"grpo_mean": float(np.mean(grpo)), "grpo_sd": float(np.std(grpo, ddof=1)),
                   "grpo_gain": float(np.mean(grpo) - rows[0]["acc"]), "grpo_seeds": len(grpo)}

    # ---- markdown ----
    out = Path("results"); out.mkdir(exist_ok=True)
    lines = ["| Run | Test accuracy (strict) | 95% CI | Gain vs baseline | 95% CI of gain | fixed / broken | McNemar p |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = f"[{r['acc_ci'][0] * 100:.1f}, {r['acc_ci'][1] * 100:.1f}]"
        if "delta" in r:
            gd = f"{r['delta'] * 100:+.2f}"
            gci = f"[{r['delta_ci'][0] * 100:+.2f}, {r['delta_ci'][1] * 100:+.2f}]"
            fb = f"{r['fixed']} / {r['broken']}"
            p = "<0.0001" if r["p"] < 1e-4 else f"{r['p']:.4f}"
        else:
            gd = gci = fb = p = "n/a"
        lines.append(f"| {r['label']} | {r['acc'] * 100:.2f}% ({r['correct']}/{r['n']}) | {ci} | {gd} | {gci} | {fb} | {p} |")
    if summary:
        lines.append(f"| **GRPO, mean of {summary['grpo_seeds']} seeds** | **{summary['grpo_mean'] * 100:.2f}% "
                     f"± {summary['grpo_sd'] * 100:.2f}** (sample SD) | | **{summary['grpo_gain'] * 100:+.2f}** | | | |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2, default=float))
    print("\n".join(lines))

    # ---- figure ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, max(4, 0.55 * len(rows) + 1.5)), sharey=True)
    ys = np.arange(len(rows))[::-1]
    for y_, r in zip(ys, rows):
        c = COLORS[r["group"]]
        a1.errorbar(r["acc"] * 100, y_, xerr=[[r["acc"] * 100 - r["acc_ci"][0] * 100], [r["acc_ci"][1] * 100 - r["acc"] * 100]],
                    fmt="o", color=c, capsize=3, lw=1.5, ms=7)
        a1.text(59.6, y_, f"{r['acc'] * 100:.1f}%", va="center", ha="right", fontsize=9)
        if "delta" in r:
            a2.errorbar(r["delta"] * 100, y_, xerr=[[r["delta"] * 100 - r["delta_ci"][0] * 100], [r["delta_ci"][1] * 100 - r["delta"] * 100]],
                        fmt="o", color=c, capsize=3, lw=1.5, ms=7)
    a1.set_yticks(ys); a1.set_yticklabels([r["label"] for r in rows])
    a1.axvline(rows[0]["acc"] * 100, color="gray", ls="--", lw=1)
    a1.set_xlim(42, 60); a1.set_xlabel("GSM8K test accuracy, strict (%), 95% Wilson CI")
    a1.set_title("Accuracy (1,319 test problems)")
    a2.axvline(0, color="gray", ls="--", lw=1)
    a2.set_xlabel("gain over baseline (points), paired bootstrap 95% CI")
    a2.set_title("Paired gain vs baseline")
    for a in (a1, a2):
        a.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/results.png", dpi=150)
    print("\nsaved results/results.md, results/results.json, figures/results.png")


if __name__ == "__main__":
    main()
