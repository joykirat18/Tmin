# TMax v1.1 pool for Qwen3.5-4B (796 tasks)

`tmax_v11_4b_pool_combined.json` lists 796 TMax v1.1 tasks that **untrained Qwen3.5-4B solves some of the time**.
They are not tasks it always passes or always fails, so every task gives an RL learning signal.
The list is ranked for prime-rl's `streaming_pool` sampler.

- **Snapshot:** built 2026-11-04T20:22:23+00:00.
- **Regenerate:** rerun `merge_pool.py` and then `pool_readme.py` in
  `experiments/zpd_screen_4b/`.

## What's in it

| Part | Tasks |
|---|---|
| hardened_verifier screen (kept 1/8-6/8) | 342 |
| zpd_screen_4b (kept 2/8-6/8) | 454 |

- **Ranks 1–342:** the `hardened_verifier` screen's pool (`hardened_verifier/export_pool.py`,
  `tmax_v11_4b_pool.json`), unchanged and in its original order. A run that reproduces that pool sees the same tasks in the same order.
- **Ranks 343–796:** tasks confirmed by the ZPD screen
  (`zpd_screen_4b`) that weren't already in the hardened_verifier pool.
  - The screen had confirmed 501 tasks; 47
    of them were already in the hardened_verifier pool.
  - The appended tasks are interleaved round-robin across task_complexity × domain, so any prefix
    stays balanced.

**By complexity:** short 245, moderate 221, complex 217, intricate 113.

**By domain:** data_science 114, data_processing 113, scientific_computing 99, file_operations 95, data_querying 89, debugging 84, security 75, system_administration 69, software_engineering 58.

## How the tasks were chosen

Both screens ran **untrained Qwen3.5-4B** (`851bf6e8`) through the same training harness:

- Vanillux v2, auto-submit;
- 64 turns, 65k context;
- 1,140 s agent budget, 180 s commands;
- temperature 1.0, 8,192 tokens per turn;
- 1 CPU / 2 GB sandboxes.

A rollout passes if the task's own verifier gives reward ≥ 1.

| | hardened_verifier pool (ranks 1–342) | ZPD screen (the rest) |
|---|---|---|
| Candidates | 864 `validated` tasks, 24 per complexity × domain cell | all 7,015 `validated` tasks, seeded random order |
| Rollouts | 4, then 4 more if split | 4; at 0/4 or 4/4 rejected, otherwise 4 more |
| Kept if | 1/8 to 6/8 passes | **2/8 to 6/8** passes |

`validated` means TMax's own strong-model check solved the task at least once
(`validation_status` in the metadata).

**Left out of the screen's part:**
- Tasks whose hardened image is an Apptainer SIF conversion (155). Docker can't load them on the
  broker hosts.
- Tasks whose sandbox a host's disk guard had to remove for writing 20–60 GB ("disk-fillers").
- Tasks with more than 6 infrastructure errors.

## Fields

Each entry in `tasks[]`:

| Field | Meaning |
|---|---|
| `rank` | 1-based draw order |
| `task_id` | directory name in the Harbor release and `task_id` in the metadata |
| `task_complexity` | short, moderate, complex or intricate (TMax generator label) |
| `domain`, `skill_type`, `primitive_skills` | TMax v1.1 taxonomy, from the metadata |
| `screen.rollouts`, `screen.passes`, `screen.pass_rate` | rollouts without an infrastructure error, verifier passes among them, and their ratio |
| `in_unhardened_pool` | the task was in the 611-task TMax v1.0 4B ZPD pool (`unhardened_verifier_stage1`) |
| `source` | which screen kept it, and its rule |

The metadata comes from
[`TMaxxx/tmax-13k-v1.1-metadata`](https://huggingface.co/datasets/TMaxxx/tmax-13k-v1.1-metadata)
at revision `bd6aa1e5`, joined on `task_id`. That is the revision the hardened_verifier pool pins, and the
build checks that its 342 entries agree with it.

## Using it

```toml
[[orchestrator.train.source]]
env.taskset.id = "tarl-vanillux-v2"
env.taskset.tasks = [...]   # tasks[].task_id, in rank order
curriculum.sampler.type = "streaming_pool"
curriculum.sampler.active = 64
curriculum.sampler.graduate_above = 0.85
curriculum.sampler.retire_below = 0.05
curriculum.sampler.min_trials = 32
curriculum.sampler.max_trials = 96
curriculum.sampler.decay = 0.5
curriculum.sampler.shuffle = false   # draw in rank order
```

The tasks come from
[`TMaxxx/tmax-13k-v1.1-harbor`](https://huggingface.co/datasets/TMaxxx/tmax-13k-v1.1-harbor)
(`tasks.zip/<task_id>/`). Before loading, drop `user = "root"` under `[agent]` and `[verifier]`;
the images already run as root. A converted copy is at
`workspace/corpora/tmax-13k-v1.1/tarl-tasks/`.

**Caveats:**
- The pass rates hold for **A6000-class generation speed**, because the time budget is
  wall-clock. Training on a much slower or faster host makes the tasks harder or easier than
  screened.
- The two screens' rules differ slightly at the low end: the hardened_verifier pool keeps 1/8, this screen
  doesn't.

## Overlap checks

| Check | Result |
|---|---|
| duplicate task_ids | 0 |
| base tasks kept, in order | True |
| appended tasks also in the base | 0 |

## Composition vs. the full TMax v1.1 corpus

Balance is the TMax paper's (arXiv 2606.23321) Eq. 1, exp(H)/N, where 1 means perfectly even.
The full corpus reproduces the paper's figures: domain 0.997 and skill type 0.738. TVD is the
total-variation distance from the full corpus. Per-category tables are in
`pool_distribution.md`.

| Axis | Balance: all 13,565 | Balance: this pool | TVD | Largest shifts |
|---|---|---|---|---|
| domain (9) | 0.997 | 0.979 | 0.072 | software_engineering 11.8% → 7.3%; data_processing 11.0% → 14.2% |
| task_complexity (4) | 1.000 | 0.964 | 0.102 | intricate 24.4% → 14.2%; short 25.5% → 30.8% |
| command_complexity (3) | 1.000 | 0.994 | 0.042 | bash, code, and system services 32.9% → 28.6%; bash-only 34.0% → 37.6% |
| skill_type (29) | 0.738 | 0.716 | 0.067 | Web Security 3.6% → 1.6%; Data I/O 1.6% → 2.9% |
| language (8) | 0.797 | 0.791 | 0.077 | C 14.2% → 8.7%; Bash 15.2% → 20.2% |

The pool is close on domain, command complexity, skill type and language. The main gap is
**fewer intricate tasks**. Two things cause it:
- TMax's strong model validated fewer of them.
- Fewer of them land in base 4B's 20–80% band.
