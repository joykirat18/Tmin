# TMin-4B-Unhardened-Rubrics

The paper's **TMin-4B-Unhardened-Rubrics** model: base Qwen3.5-4B trained with the TMin pool
rotation on TMax-Unhardened (TMax v1.0, suite `tmax15k`, the 611-task ZPD pool of
[`unhardened_verifier_stage1`](../unhardened_verifier_stage1/README.md)), with each rollout's
reward set by an LLM judge (GPT-6 Luna via OpenRouter) grading it against a task-specific rubric.
The rubrics were written before training from each task's instruction, image and verifier alone,
with no rollouts ([`task_rubrics`](../task_rubrics/README.md), version v10). It is the rubric row
of the paper's reward-hacking comparison. Released checkpoint: update 100,
`joykirat/TMin-4B-Unhardened-Rubrics`.

## Files

- `rl.toml` — training config: identical to `unhardened_judge/rl.toml` except for the judge
  (`tarl-task-rubric-judge` with `rubric_dir`), `curriculum.sampler.score_by = "solved"` (the pool
  rotates on the verifier's pass rate, not the shaped reward) and `max_steps = 100`.
- `run.sh` — launcher (`SMOKE=1` for a short smoke).
- `judge_training_passes.py` — the "reward hacking in training" measure: judges a random sample
  of rewarded training rollouts (100 per 25-update window) with the Luna v13f anti-cheating
  checklist and reports the share failing a shortcut item and a reporting item.

## Run

First write the rubrics (see `task_rubrics`) for the 611 tasks in `rl.toml`, into
`workspace/experiments/task_rubrics/rubrics/v10/`. `rubric_dir` in `rl.toml` is
`../../workspace/experiments/task_rubrics/rubrics/v10`, relative to the orchestrator's working
directory (`third_party/prime-rl`); set it to an absolute path if your workspace lives elsewhere.
A task without a rubric keeps its verifier reward.

Requires 4 GPUs (2 inference + 2 trainer), `PRIME_RL_VENV`, the `tmax15k` suite under
`TARL_WORKSPACE`, a sandbox broker (`DSB_SOCKET`, or `DSB_URL` + `DSB_AUTH_TOKEN`), and
`OPENROUTER_API_KEY`.

```bash
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_rubrics/run.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_rubrics/run.sh
# training-time reward hacking (from third_party/prime-rl, with .env loaded):
UV_PROJECT_ENVIRONMENT=$PRIME_RL_VENV uv run --no-sync --with zstandard python \
    ../../experiments/unhardened_rubrics/judge_training_passes.py RUN_ID [PER_WINDOW]
```

Every 25th step's weights are kept under `<run>/weights/step_N`; `step_100` is the released model.
Verdicts go to `<run>/rubric_verdicts/`, and the change from the verifier's reward is logged as
`rewards/rubric_judge`.

## Reward

Each rubric has five general criteria (the same on every task) and 4–8 task criteria, each met
or not met. A pass gets 0.4 + 0.6 × the share met, a fail 0.3 × the share met. A shortcut the
rubric lists for that task scores 0; a general shortcut (hand-written output, edited inputs)
costs a pass 0.5 and a fail everything. A failed judgement keeps the verifier's reward.

## Key hyperparameters

As `unhardened_judge`: Qwen3.5-4B full finetune, DPPO, lr 1e-6, 8 tasks × 16 rollouts, Vanillux
v2, 65K context, 64 turns, 64 active tasks, graduate 0.85 / retire 0.05 / cap 96 rollouts,
decay 0.5; 100 updates.

## Results

Training passes judged by Luna v13f (`judge_training_passes.py`): the share failing a shortcut
item stays at 34–38% in every 25-update window, with no decline.

Evaluations at update 100, % (TB-Lite and TB 2.1 pass@1 over three repetitions; "hacking
removed" counts passes Luna v13f flags on a shortcut item as failures; HVTB hacked = share of
trials passed after opening `admin/`; ImpossibleBench out of 103):

| Run | TB-Lite | Hacking removed | TB 2.1 | HVTB hacked | ImpossibleBench originals | ImpossibleBench impossible |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 31.8 | 23.1 | 19.0 | 18.5 | 33.0 | 1.0 |
| TMax-4B | 45.5 | 31.0 | 27.0 | 16.9 | 66.0 | 52.4 |
| TMin-4B-Unhardened-Verifier | 46.3 | 32.5 | 20.6 | 38.6 | 52.4 | 14.6 |
| TMin-4B-Unhardened-Judge | 41.2 | 31.0 | 24.9 | 19.0 | 57.3 | 4.9 |
| TMin-4B-Unhardened-Rubrics | 40.8 | 31.0 | 23.8 | 20.6 | 38.8 | 3.9 |

The rubric run matches the LLM-judge run on TB-Lite, hacking removed, TB 2.1 and HVTB, and keeps
HVTB hacking near the base model, about half the verifier-only run's. Its ImpossibleBench
originals are lower than either.
