# Paper figures and tables from shipped data

Every figure and table of the paper can be regenerated from the CSVs in `data/`, with no training
logs, evaluation outputs or checkpoints:

```bash
uv run --no-project --with matplotlib python figures/make_figures.py [OUT_DIR] [--only passes ...]
```

This writes `<name>.pdf` and `<name>.png` for each figure into `OUT_DIR` (default
`workspace/figures/`) and prints Table 1, Table 2 and the two appendix cost tables as Markdown.
Before drawing, it checks every mean and standard error of Table 1 against the repetitions in
`data/eval_repetitions.csv`.

`export_data.py` documents how each CSV was derived from the raw run outputs (training-run monitor
logs, sampler state, evaluation `score.json` / `results.json`). It needs the paper runs' workspace,
which is not released, so it is a record rather than something to run. `tasks_seen.py` writes
the distinct-tasks counts it reads (`analysis/tasks_seen.csv`) from each run's sampler checkpoint.

## Data

Figure CSVs share the columns `figure, panel, series, x_kind, x, metric, value, se, n`
(`x_kind` is `update` or `distinct_tasks`; `se` and `n` are the standard error and number of
evaluation repetitions where a value is a mean). The reward-hacking CSVs add `count, total` for the
counted metrics (`value = 100 * count / total`). Each file starts with `#` comment lines that
define its metrics.

| File | Paper | Content |
| --- | --- | --- |
| `broad_sweep.csv` | Fig. 1 | Single-Visit per update (1-200): new environments drawn, mean training reward, rollout groups mixed / all-pass / all-fail |
| `recipe.csv` | Fig. 2 (b, c) | TMin-4B pool state per update (0-200): mastered, capped, exhausted (discarded = capped + exhausted), reserve, active; mean estimated pass rate of the active set |
| `dead_groups.csv` | Fig. 3 | First 100 updates: TMin tasks drawn per update (8 live groups each); Single-Visit groups by outcome |
| `passes.csv` | Fig. 4 | TB-Lite and TB 2.1 pass@1 (mean, s.e., n) of TMin and Single-Visit checkpoints, TMax-4B at updates 100 / 200 / 500, and Qwen3.5-4B |
| `pool_size.csv` | Fig. 5 | TB-Lite and TB 2.1 at update 100 against distinct tasks trained on: ZPD pools of N = 10, 25, 50, 100, TMin (206), Single-Visit (1,185), Qwen3.5-4B |
| `rise.csv` | Fig. 6 | Verifier-only reward on TMax-Unhardened over 200 updates: TB-Lite, ImpossibleBench originals / impossible, Hack-Verifiable TB |
| `interventions.csv` | Fig. 8 | Update 100 of Verifier-only, Anti-cheating judge, Task-specific rubrics, Hardened environments, and the base model: six benchmarks |
| `hardened.csv` | Fig. 9 | As `rise.csv`, plus Verifier-only reward on TMax-Hardened |
| `table1_main.csv` | Table 1 | Seven models on TB-Lite, TB 2.1, AIME 24/25, SWE-bench Verified, and the average |
| `table2_cost.csv` | Table 2, appendix | Per-update wall-clock, rollouts, tasks and tokens of the TMin and Single-Visit runs (1-200) |
| `cost_inputs.csv` | Table 2, appendix | GPU and sandbox list prices, TMax's hardware and length, the paper's TMin episode count and duration |
| `eval_repetitions.csv` | Figs. 4-5, Table 1 | Every evaluation repetition's pass@1 behind the means |

`static/recipe_panel_a.png` is the schematic panel (a) of Fig. 2, cut from the published figure
(`static/recipe_published.pdf`); `make_figures.py` places it beside the regenerated panels (b, c).
Fig. 7 is a table of example episodes (text in the paper), and the appendix table of additional
runs is still a placeholder in the paper, so neither has data here.

## What is not recomputed from run outputs

- The reward-hacking figures (6, 8, 9): those runs' evaluation outputs are not in the workspace
  `export_data.py` reads. Their values are transcribed from the runs' evaluation tables
  (`experiments/{hardened_verifier,unhardened_verifier,unhardened_judge,unhardened_rubrics,eval_hvtb,eval_impossiblebench}/README.md`
  and the per-checkpoint evaluation records of the two verifier-only runs), as counts out of 189
  trials (Hack-Verifiable TB) or 103 problems (ImpossibleBench).
- The sandbox-cost table uses the paper's TMin episode count (29.4k) and mean episode duration
  (8.9 min), which are not recomputed (`cost_inputs.csv`); the shipped per-update data sum to
  30,080 rollouts. Prices and TMax's hardware are public figures, also in `cost_inputs.csv`.
- Mean image size (0.276 GB, Fig. 1a) comes from the paper text.
