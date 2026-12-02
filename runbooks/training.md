# Running training

Every paper run is a prime-rl configuration under `experiments/<name>/rl.toml`, started by that
folder's `run.sh`. This runbook explains what those launchers do and how to run your own
configuration. For the paper's runs step by step, see [`REPRODUCE.md`](../REPRODUCE.md).

## Before training

1. Build the environments (`scripts/setup_env.sh`) and export `PRIME_RL_VENV`.
2. Start the sandbox broker and export `DSB_URL` + `DSB_AUTH_TOKEN` (or `DSB_SOCKET`). See
   REPRODUCE.md, Stage 2.
3. Check the stack: `just doctor` (broker, Harbor, GPUs, task suites), then `just oracle dev` (the
   bundled tasks' reference solutions must earn reward 1).
4. Download the base model; training runs read the Hub offline (`HF_HUB_OFFLINE=1`).

## Backends

prime-rl is the backend every paper run uses. TRL is still wired up and tested, but it replicates
the model instead of splitting the sequence, so it cannot reach 65K-token episodes.

| | TRL | prime-rl |
| --- | --- | --- |
| module | `dppo.py` | `prime_rl_loss.py` |
| sequence parallelism | none | Ulysses over an FSDP+CP mesh |
| longest episode, 4B | short contexts only | 65,536 on two 48 GB trainer cards |

DPPO itself is backend-independent: `trust_region.py` holds the algorithm and knows only about
tensors. `tests/test_backend_equivalence.py` runs one batch through both bindings and asserts the
losses match.

The recipe attaches to prime-rl through verifiers plugins:

| piece | attaches as |
| --- | --- |
| DPPO (`prime_rl_loss.py`) | `[trainer.loss]`: an import path and kwargs |
| Vanillux v2 harness + taskset (`verifiers_harness_v2.py`, `verifiers_taskset_v2.py`) | `taskset.id` / `harness.id = "tarl-vanillux-v2"` |
| broker sandboxes (`verifiers_runtime.py`) | widens verifiers' runtime union |
| TMin streaming pool (`curriculum_pool.py`) | `curriculum.sampler.type = "streaming_pool"`, registered by `experiments/_pythonpath/sitecustomize.py` |
| anti-cheating judge (`rollout_judge/`) | judge plugin `tarl-rollout-judge` on the taskset |
| task-specific rubrics (`task_rubric*.py`) | judge plugin `tarl-task-rubric-judge` on the taskset |

## The launchers

`experiments/<name>/run.sh` checks the broker and workspace and puts `experiments/_pythonpath` on
`PYTHONPATH`, so every prime-rl process registers the streaming pool. It then calls
`experiments/_run_prime_rl.sh`, which:

- merges an optional node overlay (`--node`, e.g. the vLLM memory fraction for a GPU type) over the
  experiment config;
- claims a free block of ports, so two runs can share a host (launch them one at a time);
- writes an immutable run directory `workspace/experiments/<name>/runs/<run_id>/` with the resolved
  config, git state, package versions and logs (`trainer.log`, `orchestrator.log`, `inference.log`,
  per-environment logs under `envs/`).

Extra arguments to `run.sh` go straight to prime-rl's `rl` command. Override fields there rather
than editing a committed config:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml --max-steps 200
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml \
    --resume.dir $PWD/workspace/experiments/tmin_4b/runs/<run>/output/<run>/checkpoints/step_<N>
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml     # 2 updates
```

A config of your own can run without a launcher (`just rl path/to/rl.toml 0,1,2,3`). If it uses the
streaming pool, put `experiments/_pythonpath` on `PYTHONPATH` yourself.

## GPU layout

GPU count is `deployment.num_train_gpus + num_infer_gpus`. The trainer cards form an FSDP mesh
whose sequence dimension is `trainer.model.cp` (the number of ways each episode is split), so the
trainer card count must be a multiple of `cp`. The 4B runs use two vLLM cards (data parallel 2)
and two trainer cards (`cp = 2`) on 48 GB GPUs. The 27B runs use eight H100s: four for vLLM and
four for the trainer (`cp = 2`, two FSDP shards).
Keep the trainer cards on one NUMA node: Ulysses exchanges activations between them on every
attention layer.

## Checkpoints and weights

- Resumable checkpoints every 10 updates; the configs keep the last 3 (~51 GB each for 4B).
- Servable Hugging Face weights every `TARL_SAVE_WEIGHTS_EVERY` updates (25 in the launchers) in
  `<run>/weights/step_<N>`, copied from the trainer's weight broadcasts by
  `scripts/save_broadcasts.py`. Each directory loads directly in vLLM.
- `scripts/dcp_to_hf.py` rebuilds a servable model from a sharded trainer checkpoint when no
  broadcast was kept (the 27B runs).
- The streaming pool saves its active set, reserve order and per-task records in the orchestrator
  checkpoint and restores them on `--resume.dir`. It refuses a checkpoint naming tasks the
  taskset no longer holds; `experiments/tmin_4b/patch_resume.py` rewrites a checkpoint after a task
  swap.

## Metrics to watch

| metric | meaning |
| --- | --- |
| `reward` | mean verifier (or shaped) reward of the update's rollouts |
| `frac_reward_zero_std` | share of groups whose rollouts all scored the same ("dead" groups; ~10% for TMin, ~32% for Single-Visit). Read it together with `reward`: 0 means too hard or cut off, the maximum means saturated |
| `dppo/masked_fraction` | near zero: the trust region is inactive; near one: the policy has run away from the sampler |
| `completions/clipped_ratio` | share of episodes that ran out of budget instead of finishing |
| `judge/*` (judge runs) | share of judged rollouts kept, scaled, zeroed or failed, and API cost |

The orchestrator log also reports the streaming pool's active set, graduations and retirements.

## Gotchas

**A healthy run looks hung for the first ~20 minutes.** The trainer logs `Still waiting for the
broadcast receiver` and vLLM logs `No available shared memory broadcast block found` while vLLM
compiles. Neither is a fault. The first update is much slower than the rest, because it must
generate a whole batch of 64-turn episodes before the first optimizer step.

**Do not `kill -9` a run.** vLLM workers killed with SIGKILL never release their CUDA contexts, and
only a GPU reset frees the cards. Send SIGTERM to the launcher and wait; it stops the vLLM process
tree cleanly. `just doctor` reports leaked contexts.

**A crashed run leaves containers behind.** `uv run terminal-agent sandboxes` lists them and
`--release` reclaims them. Use it only when nothing else is training.

**Some TMax tasks fill their sandbox's disk.** A few tasks write tens of GB in minutes. Cap
container disk on the broker host. The TMin-4B task list already replaces the ones found in our
runs (`experiments/tmin_4b/replacements.json`).
