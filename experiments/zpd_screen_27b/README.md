# ZPD screen of Qwen3.6-27B on TMax-Hardened (TMax v1.1)

Screens TMax v1.1 with the untrained Qwen3.6-27B to find the tasks in its Zone of Proximal
Difficulty. Its confirmed tasks become the 553-task 27B pool of TMin-27B
([`tmin_27b`](../tmin_27b/README.md), built by `tmin_27b/make_pool.py`) and TMin-27B-Judge;
the pool is released in
[`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools).

This is the 4B screen ([`zpd_screen_4b`](../zpd_screen_4b/README.md)) with only the model and
the serving changed; `run.py`, `adaptive.py` and `summarize.py` are copies of that screen's.

## Files

- `run.py`, `adaptive.py` — the screen and its adaptive rule (as in `zpd_screen_4b`).
- `launch.sh` — starts the screen detached (`CUDA_VISIBLE_DEVICES=0,1 launch.sh screen`).
- `configs/screen.toml` — the screen config.
- `manifests/all.json` — the 4B screen's 6,860 tasks in its seeded order (the two shards
  re-interleaved); `excluded-sif.json` — the 155 SIF-image tasks; `excluded-runtime.json` — 25
  known disk-fillers dropped at startup (23 of them are among the 6,860, leaving 6,837).
- `summarize.py` — per-task pass counts and the ZPD list (`--write`).

## Design

- **Model:** `Qwen/Qwen3.6-27B` @ `8f33b989`, bf16 (55.6 GB). Its architecture is `qwen3_5`
  (64 layers, every fourth full attention). Its chat template adds a `preserve_thinking` switch;
  the client keeps all thinking (`thinking_retention = "all"`), matching that switch on. It writes
  non-string tool arguments as JSON (`true` rather than `True`).
- **Rule:** as the 4B screen. 4 repeats per task; 1–3 passes get 4 more; a task is in the ZPD at
  2–6 passes of 8. Errors are replaced; a task the disk guard removes is dropped.
- **Stopping:** at 600 tasks confirmed or in stage 2. Tasks go in random order, so a screen
  stopped early is an unbiased sample.
- **Harness:** the training harness value for value, including the 1,140 s wall-clock agent
  budget. A 27B turn on an A6000 is several times slower than a 4B one, so pass rates here include
  running out of time, as training on that hardware would.
- **Serving:** two A6000s, one vLLM replica at tensor parallel 2, up to 24 sequences, 24 trials
  in flight.

## Run

Same requirements as [`zpd_screen_4b`](../zpd_screen_4b/README.md#run), including the converted
task tree from `zpd_screen_4b/convert.py`, and `Qwen/Qwen3.6-27B` at revision `8f33b989` in the
HF cache.

```bash
CUDA_VISIBLE_DEVICES=0,1 experiments/zpd_screen_27b/launch.sh screen
python experiments/zpd_screen_27b/summarize.py --write      # pass counts, ZPD list
python experiments/tmin_27b/make_pool.py                     # the 27B training pool
```

Outputs: `$TARL_WORKSPACE/experiments/zpd_screen_27b/` (`runs/screen/`, `collections/zpd-27b/`,
`analysis/`).

## Result

3,366 tasks screened; 553 confirmed in the ZPD (8 scored rollouts, 2–6 passes) after removing 40
speech-to-text tasks, with a median screen pass rate of 0.625 (from the pool file's `summary` and
`build` fields).
