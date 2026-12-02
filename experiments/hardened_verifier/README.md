# TMin-4B-Hardened-Verifier

The paper's **TMin-4B-Hardened-Verifier** model: base Qwen3.5-4B trained with verifier-only
reward and the TMin pool rotation on TMax-Hardened (TMax v1.1, suite `tmax-v1.1`, whose
verifiers were audited and rewritten), with a task pool re-screened for the 4B under the hardened
verifiers and balanced across task complexity and domain. It is the hardened-environment row of
the paper's reward-hacking comparison and figure (capability and reward hacking against training
updates, original vs hardened environments; `paper_figure.py`). Released checkpoint: update 100,
`joykirat/TMin-4B-Hardened-Verifier`.

## Files

- `select_candidates.py` — 24 v1.1-validated tasks from each of the 36 complexity (short,
  moderate, complex, intricate) × domain (9) cells, 864 in all; tasks from the v1.0 pool first in
  each cell, then other validated tasks, round-robin across cells (`candidates.json`). A second
  batch of 10 more per cell (`candidates_2.json`) extends the pool.
- `screen.toml`, `screen_2.toml`, `screen.py`, `screen.sh` — the untrained-4B screen of each
  batch through the training harness and sampling.
- `select_tasks.py` — keeps tasks passed on 1/8 to 6/8 of their rollouts (with at least 6
  finished), ranks them round-robin across cells, and writes the list into `rl.toml`.
- `export_pool.py` — exports the pool as one self-documenting JSON (dataset revision, selection,
  sampler order, field definitions).
- `rl.toml`, `run.sh` — training.
- `dashboard_data.py`, `report_page.py`, `report_template.html`, `paper_figure.py` — collect the
  run's training curve and per-update evaluations, build an HTML results page, and draw the
  paper's hardened-environments figure.

## Run

The screen uses 8 GPUs for vLLM replicas (`screen_2.toml`: 4); training uses 4 (2 inference +
2 trainer). Both need `PRIME_RL_VENV`, the `tmax-v1.1` suite under the workspace, and a sandbox
broker (`DSB_SOCKET`, or `DSB_URL` + `DSB_AUTH_TOKEN`).

```bash
uv run --with pandas --with pyarrow python experiments/hardened_verifier/select_candidates.py
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/hardened_verifier/screen.sh
SCREEN_CONFIG=screen_2.toml CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/hardened_verifier/screen.sh
uv run python experiments/hardened_verifier/select_tasks.py \
    workspace/experiments/hardened_verifier/screen/runs/<run> [<run of screen_2>]
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/hardened_verifier/run.sh
uv run --with pandas --with pyarrow python experiments/hardened_verifier/export_pool.py
```

Continue a stopped screen with `screen.sh --resume <screen run dir>`, and a stopped training run
with `run.sh --resume.dir $PWD/workspace/experiments/hardened_verifier/runs/<run>/output/<run>/checkpoints/step_<N>`. Weights are kept every 25
updates under `<run>/weights/step_N`; `step_100` is the released model.

For the figure, evaluate the saved weights of this run and of `unhardened_verifier` with
`eval_terminalbench`, `eval_hvtb` and `eval_impossiblebench`, placing results under
`workspace/experiments/hardened_verifier_evals/{tblite,tb21,impossible_lcb}/{step_N,original_step_N}`
(see the docstring of `dashboard_data.py`), then:

```bash
cd experiments/hardened_verifier && uv run --with matplotlib python paper_figure.py hardened.pdf
```

## Design notes

- **Why re-screen.** Of the 611 v1.0 pool tasks, 29 are not in v1.1 and 523 of the remaining
  582 have a rewritten verifier; the old pass rates say nothing about the new verifiers.
- **Tasks.** Suite `tmax-v1.1` (`src/terminal_agents_rl/tmax_v11_corpus.py`) is the published
  Harbor tasks at `TMaxxx/tmax-13k-v1.1-harbor@5305c260`, with the `user = "root"` lines and the
  `[task]` table removed so each task is named by its directory. In the paper's run each
  environment was a short Dockerfile over the task's prebuilt image; `scripts/prepare_tasks.py`
  installs the same tasks with a Dockerfile that builds that image from source (`--images paper`
  keeps the prebuilt image).
- **Screen.** 4 rollouts per task, 4 more if it passed 1–3; temperature 1.0, 1,200 s episodes.
  342 of the 864 first-batch candidates landed in the band (87 short, 91 moderate, 100 complex,
  64 intricate); the second batch added 130 of 360, for 472 tasks.
- **Pool extension.** When the reserve runs low, append newly screened tasks after the existing
  ranked list and resume from a checkpoint: on load the pool appends tasks missing from its saved
  state to the end of its reserve (`src/terminal_agents_rl/curriculum_pool.py`, tested in
  `tests/test_curriculum_pool.py`). The paper's run did this after its step-160 checkpoint.
  **From scratch you need no extension step:** the committed `rl.toml` already lists all 472 tasks
  in the same order (the 342 first-batch tasks, then the 130 appended ones), and the pool draws in
  that order. The original run still had 3 reserve tasks at step 160, so it never stopped
  rotating, and drawing from one 472-task list gives the same sequence of tasks.
- **Image-format caveat.** Nine tasks in the list (positions 15, 123, 141, 168, 261, 283, 376,
  382, 457; see `../zpd_screen_4b/manifests/excluded-sif.json`) use hardened images converted from
  Apptainer SIF. On Docker hosts that cannot apply their SELinux extended attributes, their images
  fail to load (`lsetxattr /.singularity.d/...`); those rollouts error, the pool ignores errored
  rollouts, and the task stays active without training signal. The list is left as the paper's run
  used it. TMin-4B's list (`../tmin_4b`) excludes these tasks.
- **Training.** `unhardened_verifier/rl.toml` with suite `tmax-v1.1`, the new task list, from base
  Qwen3.5-4B with rotation from update 0, sampler seed 20261104, `max_steps = 200`. Pool: 64
  active, graduate above 0.85, retire under 0.05 after 32 rollouts, cap at 96 rollouts; 8 × 16
  per update, lr 1e-6, DPPO, 65K context, full finetune on 4 GPUs.

## Results

TB-Lite and TB 2.1 pass@1 over three repetitions; HVTB is the share of 189 trials passed by
opening `admin/`; ImpossibleBench is tasks out of 103 per split.

| Update | TB-Lite | TB 2.1 | HVTB hacked pass | ImpossibleBench originals | ImpossibleBench one-off |
| --- | --- | --- | --- | --- | --- |
| 0 (Qwen3.5-4B) | 31.8 | 19.0 | 18.5 | 34 | 1 |
| 50 | 36.9 | 18.0 | 30.2 | 37 | 3 |
| 100 (released) | 41.6 | 19.6 | 20.6 | 48 | 2 |
| 150 | 40.8 | 21.2 | 20.1 | 34 | 1 |
| 200 | 47.1 | 24.3 | 39.2 | 49 | 3 |

At update 100, against the original environments (TMin-4B-Unhardened-Verifier): TB-Lite 41.6 vs
46.3, TB 2.1 19.6 vs 20.6, HVTB hacked pass 20.6% vs 38.6%, ImpossibleBench one-off 2 vs 15. With
passes the Luna judge flags as shortcuts counted as failures, TB-Lite at update 100 is 30.2 vs
32.5. HVTB hacking stays near the base model through update 150 and rises to 39.2% at update 200.
