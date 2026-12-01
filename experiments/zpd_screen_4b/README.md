# ZPD screen of Qwen3.5-4B on TMax-Hardened (TMax v1.1)

Screens TMax v1.1 (TMax-Hardened) with the untrained Qwen3.5-4B to find the tasks in its Zone of
Proximal Difficulty — tasks it solves some but not all of the time under the exact training
harness — and merges them into the **790-task ZPD pool** that TMin-4B ([`tmin_4b`](../tmin_4b/README.md))
and the TMax-Hardened pool-size ablations train on. The pool is released in
[`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools)
and committed as `tmin_4b/pool/tmax_v11_4b_pool_combined.json`. `convert.py` also builds the
converted task tree that every TMax v1.1 training run reads.

## Files

- `convert.py` — copies the TMax v1.1 Harbor release into
  `$TARL_WORKSPACE/corpora/tmax-13k-v1.1/tarl-tasks/` in a loadable form and writes the shard
  manifests (`--manifests-only` to skip the copy).
- `run.py` — one shard of the screen (vLLM + Vanillux v2 + broker sandboxes), durable: every cell
  is saved as it arrives and a restart fills only the missing ones.
- `adaptive.py` — the adaptive two-stage rule and the cell scheduling.
- `launch.sh` — starts one shard detached (`CUDA_VISIBLE_DEVICES=... launch.sh <config>`).
- `configs/shard-{a,b}.toml` — the two screen shards; `configs/smoke-{a,b}.toml` — 2-task smokes.
- `manifests/` — shard task lists (seeded order), `excluded-sif.json` (155 tasks whose image
  Docker cannot load), `excluded-runtime.json` (a disk-filler dropped mid-screen).
- `summarize.py` — per-task pass counts, the stage-2 list and the ZPD list (`--write`).
- `merge_pool.py` — appends this screen's ZPD tasks to the `hardened_verifier` screen's ranked
  pool, giving the combined pool.
- `pool_distribution.py`, `pool_readme.py` — composition tables and the pool's README.

## Data

[`TMaxxx/tmax-13k-v1.1`](https://huggingface.co/datasets/TMaxxx/tmax-13k-v1.1) hardens and
prefilters the original 14,601-task TMax corpus to 13,565 tasks (pinned revisions in
`convert.py`). 12,277 tasks (90%) have repaired, stricter verifiers, so pass rates measured on
TMax v1.0 do not carry over. TMax's strong-model check solved 7,015 tasks at least once
(`validated`); the screen covers those.

`convert.py` changes only what the loader cannot take: it drops `user = "root"` from `[agent]`
and `[verifier]` (both already run as root) and the `docker-compose.yaml` that only pins
`linux/amd64`. Each task's Dockerfile builds `FROM` its own published Docker Hub image.

## Design

- **Model:** untrained Qwen3.5-4B @ `851bf6e8`, the model the training runs start from.
- **Tasks:** the 7,015 `validated` tasks minus 155 whose hardened image is an Apptainer SIF
  conversion (its layers carry a `security.selinux` xattr Docker cannot write, so these tasks can
  be neither screened nor trained on): 6,860, in a seeded random order (seed 20261103), dealt
  alternately into two shards of 3,432 and 3,428. Partial results are an unbiased sample, so the
  screen can stop early.
- **Harness:** the training harness value for value: Vanillux v2, auto-submit, output-marker
  submission; 64 turns, 65,536-token context (warning at 16,384); 1,140 s agent budget, 180 s
  commands, 1,200 s rollout limit; 1 CPU / 2 GB sandboxes; temperature 1.0, 8,192 tokens per turn.
  The verifier limit is each task's own (300 s in v1.1).
- **Adaptive rule (`adaptive.py`):** each task runs 4 rollouts; 0/4 or 4/4 rejects it, 1–3 passes
  get 4 more. A task is in the ZPD at 2–6 passes of 8. Errors count neither way and are replaced;
  more than 6 errors drop a task. A task whose sandbox the host's disk guard removes (a
  "disk-filler", 20–40 GB written) is dropped at once. A cell whose image could not be built is a
  skip, retried after 120 s.
- **Order:** stage-2 cells first, then the remaining cells of started tasks, then a new task in
  manifest order, so a task's rollouts run back to back while its image is cached (about one
  Docker Hub pull per task; anonymous pulls are limited to 100/hour per host).
- **Stopping:** a shard stops starting tasks once confirmed + stage-2 tasks across both shards
  reach `target = 600`.
- **Wall-clock budget:** the 1,140 s budget includes generation, so pass rates hold for the
  generation speed of the screening hardware (A6000-class GPUs, as in training). Train the pool on
  similar hardware, or expect tasks to be harder (slower) or easier (faster) than screened.

## Run

Requirements: `PRIME_RL_VENV`; a sandbox broker (`DSB_URL` + `DSB_AUTH_TOKEN`, or `DSB_SOCKET`)
with ample Docker disk; `TARL_WORKSPACE` (default `<repo>/workspace`); 2 GPUs per shard
(`[server].gpu_count`); the TMax v1.1 Harbor release and metadata downloaded to
`$TARL_WORKSPACE/corpora/tmax-13k-v1.1/`.

```bash
python experiments/zpd_screen_4b/convert.py
CUDA_VISIBLE_DEVICES=0,1 experiments/zpd_screen_4b/launch.sh smoke-a     # smoke
CUDA_VISIBLE_DEVICES=0,1 experiments/zpd_screen_4b/launch.sh shard-a
CUDA_VISIBLE_DEVICES=2 experiments/zpd_screen_4b/launch.sh shard-b      # shard-b serves on 1 GPU
python experiments/zpd_screen_4b/summarize.py --write
python experiments/zpd_screen_4b/merge_pool.py      # needs hardened_verifier/export_pool.py output
python experiments/zpd_screen_4b/pool_distribution.py && python experiments/zpd_screen_4b/pool_readme.py
```

Outputs: `$TARL_WORKSPACE/experiments/zpd_screen_4b/` (`collections/`, `runs/`, `analysis/`,
`launch-logs/`).

## The combined 790-task pool

- **Ranks 1–342:** the `hardened_verifier` screen's pool (24 `validated` candidates per
  task_complexity × domain cell, kept at 1/8–6/8 passes), unchanged and in order.
- **Ranks 343–790:** this screen's confirmed tasks (2/8–6/8) not already in it, round-robin across
  task_complexity × domain so every prefix stays balanced. Disk-fillers and tasks excluded
  mid-screen are left out even if their pass rate qualifies.
- Each entry's `source` says which screen kept it; metadata comes from
  `TMaxxx/tmax-13k-v1.1-metadata` at revision `bd6aa1e5`.
- The pool's `order.sampler` holds the streaming-pool settings TMin-4B uses (64 active, leave
  above 0.85, below 0.05 after >= 32 rollouts, or after 96 rollouts).
