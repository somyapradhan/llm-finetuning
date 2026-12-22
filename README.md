# LLM Post-Training: GRPO Optimisation for Mathematical Reasoning
 
This project fine-tunes Qwen2.5-0.5B-Instruct on grade-school math (GSM8K) with GRPO, a
reinforcement learning method. The training loop is written from scratch on top of MLX and
runs on a MacBook Pro with 24 GB of memory. It is compared with an untrained baseline, a
reward ablation and a non-RL baseline (rejection sampling).
 
Test accuracy on the full GSM8K test set went from 47.7% to 53.4% (mean of 3 seeds, +5.7 points).
 
![results](figures/results.png)
 
## Results
 
All numbers are on the GSM8K test set (1,319 problems), with greedy decoding and strict scoring
(the final answer must be inside `\boxed{}`). Gains are paired differences on the same problems,
with 95% bootstrap intervals.
 
| Run | Accuracy | Gain over baseline |
|---|---|---|
| Baseline (Qwen2.5-0.5B-Instruct) | 47.69% | |
| GRPO, seed 0 | 53.22% | +5.53 [+2.96, +8.04] |
| GRPO, seed 1 | 53.45% | +5.76 [+3.26, +8.26] |
| GRPO, seed 2 | 53.45% | +5.76 [+3.41, +8.19] |
| GRPO, mean of 3 seeds | 53.37% (SD 0.13) | +5.69 |
| GRPO with a format bonus in the reward | 52.84% | +5.16 [+2.81, +7.51] |
| Rejection sampling, lr 3e-6 | 51.48% | +3.79 [+1.74, +5.91] |
| Rejection sampling, lr 1e-5 | 51.71% | +4.02 [+1.67, +6.37] |
| Rejection sampling, lr 3e-5 | 50.11% | +2.43 [0.00, +4.85] |
 
What the results show:
 
- GRPO improved accuracy by about 5.7 points. All three seeds ended within 0.25 points of each other,
  and each gain is statistically significant (exact McNemar test, p < 0.0001).
- Adding a small reward for writing a boxed answer raised the boxed-answer rate from 95.7% to 97.5% but
  did not change accuracy (difference -0.38 points, p = 0.81). The improvement comes from better answers,
  not from learning the output format.
- Rejection sampling with the same sampling budget recovered most of the gain (about 4 of the 5.7 points)
  and trained in about a third of the time. GRPO was about 1.5 points higher, but a single paired test does not
  show that difference to be significant, so I do not claim GRPO is better.
 
## How it works
 
- **Model.** Qwen2.5-0.5B-Instruct with LoRA on every layer (rank 8, scale 20, 4.4M trainable parameters).
- **GRPO.** Each step samples 8 answers for each of 32 problems from the current model. A sample gets
  reward 1 if its final answer is correct. Advantages are computed within each group of 8, and the loss is the
  policy gradient plus a KL penalty to the frozen starting model (lr 3e-6, KL weight 0.05, 150 steps).
  Groups where every sample has the same reward are skipped.
- **Fast sampling.** Generation was the bottleneck, so `rollout.py` decodes many prompts at once with a
  shared KV cache. In a small timing test the cache cut generation from 2.3 to 0.3 minutes, and batching prompts
  together made a training step's sampling about 4x faster. A full test-set evaluation dropped from about
  28 minutes to a few minutes.
- **Rejection sampling baseline.** Sample 8 answers for 4,800 problems from the base model, keep the correct
  ones (up to 4 per problem) and fine-tune on them with the same LoRA setup.
 
## Evaluation
 
- Every model is scored with the same prompt, greedy decoding and a 512-token limit.
- The batched evaluation (`--batch-size 64`) is used for all comparisons. It scores the baseline at 47.7%;
  decoding one problem at a time gives 48.7%, because batching changes the floating-point numerics slightly.
- Settings were chosen using 500 problems held out from the GSM8K training split. The test set was used to score
  finished runs, apart from reading five outputs to see how a failed run went wrong.
- Models are compared on the same problems with an exact McNemar test and a bootstrap interval.
 
## What went wrong along the way
 
- **The first run collapsed.** With lr 2e-5, validation accuracy fell from 0.64 to 0.10 in 25 steps and the outputs turned
  into repetition loops. The logs showed it early: the KL to the starting model was already 0.03 after the first
  update, where a healthy run shows about 0.001. Rewards then fell to zero and training stopped changing the model.
  Lowering the learning rate to 3e-6 fixed it.
- **A stable run that learned nothing.** With 8 problems per step the validation score stayed flat. Raising the
  batch to 32 problems per step and training for 150 steps gave the first real gains. I did not test batch size
  on its own, so I cannot say which change mattered.
 
## Limitations
 
- The three GRPO seeds used the same training problems in the same order, so the spread between them likely
  understates the real variation. The ablation and each rejection-sampling setting have a single seed.
- The held-out validation problems come from the GSM8K training split, which the model may have seen during its own
  training. Validation accuracy (about 65%) is much higher than test accuracy and is used only to monitor training.
 
## Setup and usage
 
```bash
pip install -e .
python scripts/eval_gsm8k.py --batch-size 64 --out runs/base_batched            # baseline
python scripts/ceiling_check.py --n 500 --k 8 --out runs/ceiling_base           # headroom check
python scripts/grpo.py --name grpo_v2_p32_s0 --prompts-per-step 32 --group-size 8 \
    --steps 150 --val-size 500 --eval-n 500 --eval-every 25 --seed 0            # about 105 min
python scripts/eval_gsm8k.py --batch-size 64 --adapter runs/grpo_v2_p32_s0/adapter \
    --out runs/grpo_v2_p32_s0/eval
python scripts/compare_runs.py runs/base_batched runs/grpo_v2_p32_s0/eval       # paired test
python scripts/rft.py --name rft_s0                                             # rejection sampling
python scripts/results_report.py                                                # table and figure
```
 
The code is in `src/rlft/` and the command-line scripts are in `scripts/`. `docs/` holds the baseline
evaluation notes. The experiments were run before the code was reorganised into this layout (git tag
`pre-refactor`); the reorganised code was checked to give identical outputs.
 
