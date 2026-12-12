GSM8K Baseline Evaluation — Qwen2.5-0.5B-Instruct

1. Overview

This experiment establishes the baseline performance of Qwen2.5-0.5B-Instruct on the GSM8K mathematical reasoning benchmark before applying Group Relative Policy Optimization (GRPO).

Two evaluations were conducted:

1. Initial smoke test to verify model inference and estimate generation speed.
2. Full evaluation to establish baseline accuracy and inference throughput.

The objective is to establish reproducible performance metrics for comparison against future GRPO-trained models.

2. Hardware and Environment

Component | Specification
Device | Apple MacBook Pro
Chip | Apple M5 Pro
Unified Memory | 24 GB
Model | Qwen/Qwen2.5-0.5B-Instruct
Dataset | GSM8K
Adapter | None
Evaluation script | eval_gsm8k.py
Maximum generation tokens | 512

3. Model Configuration

Model:

Qwen/Qwen2.5-0.5B-Instruct

System prompt:

text

Please reason step by step, and put your final answer within \boxed{}.


Generation configuration:

json

{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "adapter": null,
  "max_tokens": 512
}


4. Evaluation 1: Initial Smoke Test

The initial smoke test was performed to verify that:

- The model loaded successfully.
- GSM8K inference worked correctly.
- Generated responses followed the requested answer format.
- Inference speed was suitable for further experimentation.

Observed performance

Metric | Result
Inference speed | ~1.3 seconds/sample
Exact sample count | Not recorded
Accuracy | Not recorded

The smoke test established an initial expected inference speed of approximately 1.3 seconds per sample.

5. Evaluation 2: Full GSM8K Evaluation

The full evaluation was performed using:

bash

caffeinate -dimsu python eval_gsm8k.py \
  --max-tokens 512 \
  --out runs/base_0p5b_test


The MacBook was kept connected to power with its lid open.

Sleep-prevention assertions were verified using:

bash

pmset -g assertions


Results

json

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


Performance summary

Metric | Result
Evaluation samples | 1,319
Strict accuracy | 48.75%
Lenient accuracy | 49.66%
Format compliance | 93.71%
Truncation rate | 4.93%
Mean response length | 307.50 tokens
Total runtime | 1,718.18 seconds
Total runtime | 28 min 38 sec
Inference speed | 1.303 seconds/sample
Throughput | 0.767 samples/second

Throughput calculation

text

Total runtime / Number of samples

1718.1764 / 1319

= 1.3029 seconds/sample


Measured inference speed: approximately 1.30 seconds/sample.

6. Comparison: Smoke Test vs Full Evaluation

Metric | Smoke Test | Full Evaluation
Samples | Not recorded | 1,319
Inference speed | ~1.30 s/sample | 1.303 s/sample
Strict accuracy | Not recorded | 48.75%
Lenient accuracy | Not recorded | 49.66%
Format compliance | Not recorded | 93.71%

The full evaluation reproduced the inference speed observed during the initial smoke test.

This provides a consistent baseline for subsequent experiments.

7. Initial Observations

Accuracy

The model achieved 48.75% strict accuracy and 49.66% lenient accuracy.

These metrics will serve as the reference point for measuring improvements after GRPO.

Response formatting

The model achieved a 93.71% format compliance rate.

The model generally followed the instruction to place its final answer inside \boxed{}.

Response truncation

The truncation rate was 4.93%.

This should be investigated before increasing generation lengths or beginning GRPO training.

Response length

The mean response length was approximately 307.5 tokens.

This is relevant when estimating the computational requirements of generating multiple responses per prompt during GRPO.

8. Implications for GRPO

The baseline establishes the following reference metrics:

Metric | Baseline
Strict accuracy | 48.75%
Lenient accuracy | 49.66%
Format compliance | 93.71%
Mean response length | 307.50 tokens
Inference speed | 1.303 seconds/sample

Future GRPO experiments should evaluate:

1. Number of generations per prompt.
2. Generation length and truncation.
3. Training batch size.
4. LoRA configuration.
5. Memory consumption.
6. Training throughput.
7. Accuracy improvements after GRPO.

9. Limitations

- This experiment evaluates inference performance only.
- No adapter was used.
- No GRPO training was performed.
- Smoke-test accuracy and exact sample count were not recorded.
- GRPO training throughput will differ from inference throughput.

10. Conclusion

Qwen2.5-0.5B-Instruct successfully completed a 1,319-sample GSM8K baseline evaluation on an Apple M5 Pro MacBook Pro with 24 GB unified memory.

The full evaluation achieved:

- 48.75% strict accuracy.
- 49.66% lenient accuracy.
- 93.71% format compliance.
- 1.303 seconds per sample.

The smoke test and full evaluation demonstrated consistent inference speed.

Experiment status: Baseline inference evaluation completed.