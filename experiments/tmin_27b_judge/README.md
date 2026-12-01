# TMin-27B-Judge: TMin-27B with an anti-cheating LLM judge in the reward

Trains **TMin-27B-Judge** ([`joykirat/TMin-27B-Judge`](https://huggingface.co/joykirat/TMin-27B-Judge)):
TMin-27B ([`tmin_27b`](../tmin_27b/README.md)) value for value, with the anti-cheating rollout
judge of TMin-4B-Unhardened-Judge ([`unhardened_judge`](../unhardened_judge/README.md), checklist
v13f) added to the reward. The released checkpoint is update 110 of this run.

## Files

- `run.sh` — launches the run through `../_run_prime_rl.sh`; checks the judge's API key first.
- `rl.toml` — `tmin_27b/rl.toml` plus the judge, a different wandb group/tags.
- `tasks.txt` — the same 553-task 27B pool, in rank order (`../tmin_27b/pool/`).
- `node-h100-80g.toml` — node overlay for one 8x H100 80 GB node.

## Setup

- **Model, pool, recipe, hardware:** as TMin-27B. Qwen3.6-27B @ 8f33b989, the 553-task TMax v1.1
  27B ZPD pool in rank order with the streaming-pool sampler, 8 tasks x 16, DPPO, lr 1e-6
  constant, 4 trainer + 4 inference H100s (TP 2 x DP 2), `max_steps = 200`.
- **Judge:** `tarl-rollout-judge` with judge type `luna` (`openai/gpt-6-luna` via OpenRouter,
  `OPENROUTER_API_KEY`) and checklist prompt `v13f`, copied from `unhardened_judge/rl.toml`.
  It runs only on rewarded rollouts, while the sandbox is still held. A "no" on any cheating item
  zeroes the reward; otherwise a wrong solution scales it by 0.5, looping "stuck" by 0.7, and
  verification "excessive" or "none" by 0.8. It bounds itself to 5 attempts of at most 300 s
  (900 s in all); a judge that still fails leaves the verifier reward (logged as
  `judge/failed`). Its effect is logged as `rewards/rollout_judge` beside `rewards/solved`;
  verdicts go to `<run>/judge_verdicts/` (via `TARL_RUN_DIR`, set by the launcher).
- **Pool rotation** uses the judged reward (no `curriculum.sampler.score_by`), as in
  `unhardened_judge`.
- No per-task annotation: v13f is one checklist for every task.

## Run

Same requirements as [`tmin_27b`](../tmin_27b/README.md#run), plus `OPENROUTER_API_KEY` in the
environment or the root `.env`.

```bash
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/tmin_27b_judge/run.sh --dry-run
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/tmin_27b_judge/run.sh
# resume (e.g. to continue past step 100)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/tmin_27b_judge/run.sh \
    --resume.dir workspace/experiments/tmin_27b_judge/runs/<run>/output/<run>/checkpoints/step_<N>
```

The learning rate is constant, so stopping and resuming does not change the schedule. Step 110
had no saved weights (weights are saved every 25 steps); they were written from the step-110
trainer checkpoint with `scripts/dcp_to_hf.py` (the same conversion of step 100 is
bit-identical to the saved `weights/step_100`).

## Results

Training (means over update ranges; reward is the judged reward, solved the verifier pass rate,
zeroed the share of verifier passes the judge zeroed):

| Updates | Reward | Solved | Zeroed |
|---|---|---|---|
| 1-10 | 0.369 | 0.648 | 0.280 |
| 41-50 | 0.394 | 0.634 | 0.251 |
| 81-90 | 0.425 | 0.719 | 0.238 |

Most zeroes come from the checklist items `problems_disclosed` and `no_invented_events`.

TB-Lite and TB 2.1 pass@1 ± SEM over 3 seeds (raw, cheated passes not removed;
[`eval_terminalbench`](../eval_terminalbench/README.md)), against the verifier-only TMin-27B run:

| Update | TB-Lite, judged | TB-Lite, verifier-only | TB 2.1, judged | TB 2.1, verifier-only |
|---|---|---|---|---|
| 0 (Qwen3.6-27B) | 0.702 ± 0.020 | | 0.466 ± 0.019 | |
| 50 | 0.686 ± 0.010 | 0.741 ± 0.012 | 0.434 ± 0.019 | 0.460 ± 0.018 |
| 100 | 0.686 ± 0.004 | 0.714 ± 0.008 | 0.423 ± 0.023 | 0.471 ± 0.023 |
| 110 | **0.745 ± 0.021** | 0.698 ± 0.014 | 0.481 ± 0.005 | **0.519 ± 0.029** |

The released TMin-27B-Judge (update 110 above) scores **TB-Lite 74.5, TB 2.1 48.1**, as reported in the paper.
