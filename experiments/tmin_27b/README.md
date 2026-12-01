# TMin-27B: TMin on Qwen3.6-27B

Trains **TMin-27B** ([`joykirat/TMin-27B`](https://huggingface.co/joykirat/TMin-27B)), the
27B result of the paper: the TMin-4B recipe ([`tmin_4b`](../tmin_4b/README.md)) applied value for
value to Qwen3.6-27B, on a ZPD pool screened for that model ([`zpd_screen_27b`](../zpd_screen_27b/README.md))
from TMax-Hardened (TMax v1.1), with verifier reward. The paper reports update 100.

## Files

- `run.sh` — launches the run through the shared `../_run_prime_rl.sh` with the node overlay.
- `rl.toml` — the training config (generated; do not edit by hand).
- `rl.template.toml` — the config template; its header lists everything that differs from TMin-4B.
- `make_pool.py` — ranks the 27B screen's ZPD tasks into `pool/tmax_v11_27b_pool.json`.
- `make_config.py` — renders `rl.toml` and `tasks.txt` from the pool and the template.
- `pool/tmax_v11_27b_pool.json` — the 553-task pool (also in `joykirat/TMin-ZPD-Pools`).
- `tasks.txt` — the pool's task ids in rank order.
- `manifests/excluded-speech.json` — 40 speech-to-text tasks left out of the pool (see below).
- `node-h100-80g.toml` — node overlay for one 8x H100 80 GB node.
- `check_resolved.py` — re-parses a dry run's resolved subconfigs the way each launched process
  will (`python check_resolved.py <run>/output/.../resolved`); `rl --dry-run` alone does not.

## Run

Requirements: one node with 8x H100 80 GB and enough host RAM for CPU-offloaded fp32 weights,
gradients and AdamW state; `PRIME_RL_VENV` (the prime-rl environment); a sandbox broker reachable
through `DSB_URL` + `DSB_AUTH_TOKEN`; `TARL_WORKSPACE` on persistent storage (default
`<repo>/workspace`) holding the converted TMax v1.1 tree at `corpora/tmax-13k-v1.1/tarl-tasks`
(built by `../zpd_screen_4b/convert.py`); `Qwen/Qwen3.6-27B` at revision `8f33b989` in the HF
cache (`run.sh` sets `HF_HUB_OFFLINE=1`).

```bash
# optional: rebuild the pool from the screen's collections, then the config
python experiments/tmin_27b/make_pool.py
python experiments/tmin_27b/make_config.py

SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/tmin_27b/run.sh --dry-run   # config check
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/tmin_27b/run.sh
# resume from a checkpoint
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/tmin_27b/run.sh \
    --resume.dir $PWD/workspace/experiments/tmin_27b/runs/<run>/output/<run>/checkpoints/step_<N>
```

Outputs go to `$TARL_WORKSPACE/experiments/tmin_27b/runs/<run>/`. Servable bf16 weights are
saved every 25 steps (`weights/step_25`, ...; `TARL_SAVE_WEIGHTS_EVERY`); resumable checkpoints
every 10 steps, keeping the last two (~0.3 TB each). Weights for a checkpointed step without
saved weights can be written from the trainer checkpoint with `scripts/dcp_to_hf.py`.

## Design

Identical to TMin-4B — 8 tasks x 16 rollouts per update, DPPO loss (TV, threshold 0.1), lr 1e-6
constant, the streaming-pool sampler with the same settings and seed (64 active; leave above 0.85,
below 0.05 after >= 32 rollouts, or after 96 rollouts), Vanillux v2 harness with 64 turns and 65K
context, the same sampling — except:

- **Model:** `Qwen/Qwen3.6-27B` @ `8f33b989`, the snapshot the ZPD screen served.
- **Tasks:** `pool/tmax_v11_27b_pool.json`, 553 tasks built by `make_pool.py`: 8 scored
  rollouts with 2–6 passes in the 27B screen, no disk-guard removal, not in the screen's runtime
  exclusions, minus 40 speech-to-text tasks (each visit of 16 rollouts installs a speech stack and
  costs ~170 GB of sandbox disk). Ordered round-robin across task_complexity x domain, so every
  prefix is balanced; sampler settings copied from the 4B pool file.
- **Renderer:** `qwen3.6` with `thinking_retention = "all"` (as the screen's client).
  `preserve_thinking = true` is stated explicitly: prime-rl writes every default into the resolved
  config, and the default would contradict `thinking_retention`.
- **Hardware:** 4 trainer GPUs (FSDP, context parallel 2, fp32 weights/gradients/AdamW state
  offloaded to CPU with `fsdp_cpu_offload`; offloading only the moments ran out of memory) and 4
  inference GPUs (2 vLLM replicas at tensor parallel 2). LM-head chunk size 2,048 tokens (memory
  only, no numerical change). Activation offloading is off: its pinned buffers never shrink.
- **Steps:** `max_steps = 200`; the released model is update 100.

## Results

TMin-27B at update 100: **TB-Lite 71.4, TB 2.1 47.1** (pass@1, 3 seeds; evaluated with
[`eval_terminalbench`](../eval_terminalbench/README.md)). The anti-cheating-judge variant is
[`tmin_27b_judge`](../tmin_27b_judge/README.md).
