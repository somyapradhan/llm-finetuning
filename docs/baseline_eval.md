# GSM8K baseline evaluation: Qwen2.5-0.5B-Instruct
 
> **Which baseline is this?** This note records the **sequential** baseline: one problem decoded at a
> time, run with the pre-refactor `eval_gsm8k.py` (the same arguments work now as
> `python scripts/eval_gsm8k.py`). It scored **48.75% strict**.
> Every comparison in the README uses the **batched** baseline instead (`--batch-size 64`,
> **47.69% strict**, `runs/base_batched`), because the fine-tuned models are scored in batched mode and
> batching changes the floating-point numerics slightly. The two baselines differ by about one point.
 
## 1. Overview
 
This experiment establishes the baseline performance of Qwen2.5-0.5B-Instruct on the GSM8K
mathematical reasoning benchmark before applying Group Relative Policy Optimization (GRPO).
 
Two kinds of evaluation were run:
 
1. Two 20-problem smoke tests to verify inference, choose the generation limit and estimate speed.
2. A full evaluation of the 1,319-problem test set to establish baseline accuracy and throughput.
 
The objective is a reproducible reference for comparison against GRPO-trained models.
 
## 2. Hardware and environment
 
| Component | Specification |
|---|---|
| Device | Apple MacBook Pro |
| Chip | Apple M5 Pro |
| Unified memory | 24 GB |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Dataset | GSM8K test split |
| Adapter | None |
| Evaluation script | `eval_gsm8k.py` (sequential) |
| Maximum generation tokens | 512 |
 
## 3. Model configuration
 
System prompt:
 
```text
Please reason step by step, and put your final answer within \boxed{}.
```
 
Generation configuration:
 
```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "adapter": null,
  "max_tokens": 512
}
```
 
Decoding is greedy.
 
## 4. Evaluation 1: smoke tests
 
Two runs on the first 20 test problems, to check that the model loads, that GSM8K inference works,
that responses follow the requested answer format, and that speed is workable.
 
| Setting | Strict acc. | Lenient acc. | Format rate | Truncated | Mean tokens | Speed |
|---|---|---|---|---|---|---|
| `--max-tokens 400` | 25% | 25% | 85% | 10% | 308.6 | 1.4 s/sample |
| `--max-tokens 512` | 30% | 30% | 95% | 0% | 313.2 | 1.3 s/sample |
 
The 400-token limit cut off 10% of responses, which count as wrong because they never reach the
boxed answer. The limit was therefore raised to **512**, and 512 is used for every later experiment.
With only 20 problems the accuracy is uninformative (the error bar is about ±10 points); the runs were
for plumbing and speed.
 
## 5. Evaluation 2: full GSM8K test set
 
Command:
 
```bash
caffeinate -dims python eval_gsm8k.py \
  --max-tokens 512 \
  --out runs/base_0p5b_test
```
 
The MacBook was connected to power with its lid open, and the sleep-prevention assertions were checked with:
 
```bash
pmset -g assertions
```
 
### Results
 
```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "adapter": null,
  "n": 1319,
  "max_tokens": 512,
  "strict_acc": 0.4874905231235785,
  "lenient_acc": 0.4965883244882487,
  "format_rate": 0.9370735405610311,
  "truncated_rate": 0.04927975739196361,
  "mean_response_tokens": 307.50341167551176,
  "wall_clock_s": 1718.1764278411865
}
```
 
| Metric | Result |
|---|---|
| Evaluation samples | 1,319 |
| Strict accuracy | 48.75% |
| Lenient accuracy | 49.66% |
| Format compliance | 93.71% |
| Truncation rate | 4.93% |
| Mean response length | 307.50 tokens |
| Total runtime | 1,718 s (28 min 38 s) |
| Inference speed | 1.303 s/sample |
| Throughput | 0.767 samples/s |
 
Throughput: 1718.18 s / 1319 samples = 1.303 s per sample.
 
### An earlier run that took six hours
 
The first full run, written to `runs/base_0p5b` with the same arguments but without sleep prevention,
reported a wall clock of 21,957 s (about 6.1 hours). The accuracy, format rate and truncation rate were
**identical** to the rerun above, so the generated answers were the same. The extra time came from the
Mac going to sleep during the run: the timer counts sleep time. The rerun with `caffeinate -dims` is the
reference for speed. The identical accuracies also show that greedy decoding is reproducible.
 
## 6. Smoke tests versus the full evaluation
 
| Metric | Smoke test (512 tokens, 20 problems) | Full evaluation |
|---|---|---|
| Samples | 20 | 1,319 |
| Inference speed | 1.3 s/sample | 1.303 s/sample |
| Strict accuracy | 30% (not reliable at n = 20) | 48.75% |
| Lenient accuracy | 30% | 49.66% |
| Format compliance | 95% | 93.71% |
 
The full evaluation reproduced the speed seen in the smoke test. The smoke-test accuracy is not
comparable to the full result because 20 problems is far too few.
 
## 7. Observations
 
**Accuracy.** 48.75% strict and 49.66% lenient. The strict-to-lenient gap is under one point, so output
format is a minor factor.
 
**Response formatting.** 93.71% of responses put their final answer in `\boxed{}`.
 
**Truncation.** 4.93% of responses hit the 512-token limit and are scored wrong. This is also why the
limit was not lowered.
 
**Response length.** The mean response is about 307.5 tokens, which sets the cost of generating several
responses per prompt during GRPO.
 
## 8. Implications for GRPO
 
| Metric | Baseline |
|---|---|
| Strict accuracy | 48.75% |
| Lenient accuracy | 49.66% |
| Format compliance | 93.71% |
| Mean response length | 307.50 tokens |
| Inference speed | 1.303 s/sample |
 
Things to examine in the training experiments: number of generations per prompt, generation length and
truncation, batch size, LoRA configuration, memory use, training throughput and the accuracy change after
GRPO.
 
## 9. Limitations
 
- Inference performance only: no adapter and no GRPO training.
- One decoding configuration (greedy, 512 tokens, one prompt).
- The sequential run is not directly comparable with batched evaluations (see the note at the top).
- GRPO training throughput will differ from inference throughput.
 
## 10. Conclusion
 
Qwen2.5-0.5B-Instruct completed a full 1,319-problem GSM8K evaluation on an Apple M5 Pro with 24 GB of
unified memory: 48.75% strict accuracy, 49.66% lenient accuracy, 93.71% format compliance and 1.303
seconds per sample. A first run that reported six hours was caused by the machine sleeping and produced
identical answers.
 