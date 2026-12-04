<h1 align="center">TMin</h1>

<p align="center">
  <b>Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute</b>
</p>

<p align="center">
  📜 <a href="https://arxiv.org/abs/2612.04874">Paper</a> ·
  🤗 <a href="https://huggingface.co/collections/joykirat/tmin-6b0ef83f6100469b120f2bf2">Models &amp; data</a> ·
  📦 <a href="https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools">ZPD task pools</a> ·
  🧭 <a href="REPRODUCE.md">Reproduction guide</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white">
  <img alt="Backend" src="https://img.shields.io/badge/RL-prime--rl%20%2B%20DPPO-6D28D9.svg">
</p>

This repository holds the code, configs and evaluation scripts for every run in the TMin paper. The
paper describes the method and the results. This README covers how to run the code and which numbers
you should get.

<p align="center">
  <img src="assets/recipe.png" alt="The TMin recipe: a ZPD pool from the TMax corpus feeds a rotating active set of 64 environments" width="100%">
</p>

**TMin** post-trains terminal agents with RL on a small pool of tasks that the untrained model
sometimes solves (its *Zone of Proximal Difficulty*, ZPD). It keeps 64 of them active and replaces
each task once the model masters it or keeps failing it. The baseline, **Single-Visit**, visits each
of thousands of TMax environments once, as TMax does.

## Numbers you should get

| Model | Hardware | Updates | Wall-clock | TB-Lite | TB 2.1 | AIME 24/25 | SWE-bench Verified |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (base) | – | 0 | – | 31.4 ± 2.4 | 16.9 ± 1.4 | 51.7 ± 2.0 | 27.0 ± 1.0 |
| **TMin-4B** | 4× RTX 6000 Ada (48 GB) | 100 | 2.4 days | 44.9 ± 1.1 | 24.1 ± 0.9 | 82.1 ± 0.8 | 39.3 ± 0.3 |
| TMin-4B, revision `step-200` | 4× RTX 6000 Ada (48 GB) | 200 | 6.4 days | 48.6 ± 2.1 | 27.0 ± 0.9 | – | – |
| Single-Visit-4B | 4× RTX 6000 Ada (48 GB) | 100 | 3.3 days | 38.4 ± 2.6 | 20.6 ± 1.8 | 65.0 ± 2.2 | 30.3 ± 0.7 |
| Qwen3.6-27B (base) | – | 0 | – | 70.2 ± 2.0 | 46.6 ± 1.9 | 92.5 ± 0.5 | 56.7 ± 1.2 |
| **TMin-27B** | 8× H100 80 GB | 100 | 2.7 days | 71.4 ± 0.8 | 47.1 ± 2.3 | 95.4 ± 1.0 | 59.7 ± 0.3 |
| TMin-27B-Judge | 8× H100 80 GB | 100 | 2.1 days | 74.5 ± 2.1 | 48.1 ± 0.5 | – | – |

<sub>Pass@1 (%), mean ± one standard error over evaluation repetitions (three for TerminalBench), with
this repository's harness and Docker sandboxes. Wall-clock is the summed per-update training time from
the run logs, without evaluation or restarts. 4B runs use two GPUs for the trainer and two for vLLM;
27B runs use four and four. SWE-bench Verified is scored on a fixed 100-task subset
([`experiments/eval_ood_and_hacking`](experiments/eval_ood_and_hacking)). Numbers for the
reward-hacking models are in their model cards and experiment folders.</sub>

## Quickstart

```bash
# Clone with submodules. The HTTPS rewrite lets prime-rl's nested submodules clone without SSH keys.
git -c url."https://github.com/".insteadOf=git@github.com: clone --recursive https://github.com/joykirat18/Tmin.git
cd Tmin
scripts/setup_env.sh cu130                  # needs uv >= 0.11.1; builds project + prime-rl environments (cu129 for 570-series drivers)
export PRIME_RL_VENV=$PWD/.venvs/cu130/prime-rl-venv
uv run pytest                               # unit tests: no GPU, Docker or network needed
```

Rollouts run in Docker containers created by a small **sandbox broker**, so training never touches the
Docker socket:

```bash
cd third_party/docker-sandbox-broker && uv sync --frozen
export DSB_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run docker-sandbox-broker --host 127.0.0.1 --port 8766          # keep running (tmux)

# in the shell that trains or evaluates:
export DSB_URL=http://127.0.0.1:8766 DSB_AUTH_TOKEN=...
just doctor && just oracle dev               # broker, GPUs, suites; reference solutions earn reward 1
```

**Evaluate a released model** on TerminalBench-Lite (4 GPUs, three repetitions):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tblite tmin_4b
```

**Train TMin-4B** (4× 48 GB GPUs):

```bash
uv run python scripts/prepare_tasks.py                                                   # install the training tasks
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml                # 2-update smoke test
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml --max-steps 200
```

**Serve a model** for your own use. These checkpoints are agents trained in a one-`bash`-tool
harness, so expect the best results inside one:

```bash
vllm serve joykirat/TMin-4B --max-model-len 65536 --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml --reasoning-parser qwen3 --language-model-only
```

### Reproducing with a coding agent

[`REPRODUCE.md`](REPRODUCE.md) is a staged guide for humans and coding agents alike (Claude Code,
Codex, Cursor, …). For each step it gives the command, the check that confirms it worked, the expected
numbers, and the cost. Point your agent at it, for example:

> *Read `REPRODUCE.md` and follow Stages 1–4 to evaluate `joykirat/TMin-4B` on
> TerminalBench-Lite. Stop and report if any check fails.*

## Released models and data

| Name | Base | Environments | Reward | Hugging Face |
|---|---|---|---|---|
| **TMin-4B** | Qwen3.5-4B | TMax-Hardened | verifier | [`joykirat/TMin-4B`](https://huggingface.co/joykirat/TMin-4B) |
| Single-Visit-4B | Qwen3.5-4B | TMax-Hardened, each visited once | verifier | [`joykirat/Single-Visit-4B`](https://huggingface.co/joykirat/Single-Visit-4B) |
| **TMin-27B** | Qwen3.6-27B | TMax-Hardened | verifier | [`joykirat/TMin-27B`](https://huggingface.co/joykirat/TMin-27B) |
| **TMin-27B-Judge** | Qwen3.6-27B | TMax-Hardened | verifier + anti-cheating judge | [`joykirat/TMin-27B-Judge`](https://huggingface.co/joykirat/TMin-27B-Judge) |
| TMin-4B-Unhardened-Verifier | Qwen3.5-4B | TMax-Unhardened | verifier | [`joykirat/TMin-4B-Unhardened-Verifier`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Verifier) |
| TMin-4B-Unhardened-Judge | Qwen3.5-4B | TMax-Unhardened | verifier + anti-cheating judge | [`joykirat/TMin-4B-Unhardened-Judge`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Judge) |
| TMin-4B-Unhardened-Rubrics | Qwen3.5-4B | TMax-Unhardened | task-specific rubrics | [`joykirat/TMin-4B-Unhardened-Rubrics`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Rubrics) |
| TMin-4B-Hardened-Verifier | Qwen3.5-4B | TMax-Hardened | verifier | [`joykirat/TMin-4B-Hardened-Verifier`](https://huggingface.co/joykirat/TMin-4B-Hardened-Verifier) |
| **ZPD task pools** | – | TMax v1.0 and v1.1 | – | [`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools): 4B and 27B pools in training order, with screening stats, and every pool task as a standalone environment |

> [!WARNING]
> The four `Unhardened` / `Hardened` 4B models are research artifacts for studying reward hacking.
> They may edit tests, read hidden reference files or hard-code outputs to pass verifiers. Do not run
> them with access to systems or data you care about.

<details>
<summary><b>Experiments</b></summary>

One folder per training run or evaluation, each with its config, launcher and README.

| Folder | Produces |
|---|---|
| [`zpd_screen_4b`](experiments/zpd_screen_4b) | ZPD pool for Qwen3.5-4B on TMax v1.1 (`TMin-ZPD-Pools:tmin_4b`) |
| [`zpd_screen_27b`](experiments/zpd_screen_27b) | ZPD pool for Qwen3.6-27B (`TMin-ZPD-Pools:tmin_27b`) |
| [`tmin_4b`](experiments/tmin_4b) | **TMin-4B** |
| [`one_pass_and_pool_size`](experiments/one_pass_and_pool_size) | **Single-Visit-4B** and the pool-size ablation |
| [`tmin_27b`](experiments/tmin_27b) | **TMin-27B** |
| [`tmin_27b_judge`](experiments/tmin_27b_judge) | **TMin-27B-Judge** |
| [`unhardened_verifier_stage1`](experiments/unhardened_verifier_stage1), [`unhardened_verifier`](experiments/unhardened_verifier) | **TMin-4B-Unhardened-Verifier** (updates 0–50, then 50–200) |
| [`unhardened_judge`](experiments/unhardened_judge) | **TMin-4B-Unhardened-Judge** |
| [`task_rubrics`](experiments/task_rubrics), [`unhardened_rubrics`](experiments/unhardened_rubrics) | task rubrics, then **TMin-4B-Unhardened-Rubrics** |
| [`hardened_verifier`](experiments/hardened_verifier) | **TMin-4B-Hardened-Verifier** |
| [`eval_terminalbench`](experiments/eval_terminalbench) | TB-Lite and TB 2.1 evaluations |
| [`eval_ood_and_hacking`](experiments/eval_ood_and_hacking) | AIME, SWE-bench Verified, Hack-Verifiable TB, ImpossibleBench, hacking-removed scores |
| [`eval_hvtb`](experiments/eval_hvtb), [`eval_impossiblebench`](experiments/eval_impossiblebench) | the two reward-hacking benchmarks |

Every training folder has a `run.sh` that launches prime-rl through `experiments/_run_prime_rl.sh`.
That launcher records provenance (git state, resolved config, package versions) in an immutable run
directory under `workspace/experiments/<folder>/runs/`. [`figures/`](figures) holds the data behind
every figure and table of the paper, and `make_figures.py` to regenerate them.

</details>

<details>
<summary><b>Repository layout</b></summary>

| Path | What it holds |
|---|---|
| `src/terminal_agents_rl/` | The library and `terminal-agent` CLI: DPPO loss (`trust_region.py`, `prime_rl_loss.py`), the TMin streaming pool (`curriculum_pool.py`), the Vanillux v2 harness and taskset (`verifiers_harness_v2.py`, `verifiers_taskset_v2.py`), the anti-cheating judge (`rollout_judge/`), task-specific rubrics (`task_rubric*.py`), ZPD screening (`screening*.py`), evaluation (`eval_*.py`, `evaluation.py`), corpora (`tmax_corpus.py`, `tmax_v11_corpus.py`). |
| `src/tarl_*` | prime-rl / verifiers plugins: `tarl_vanillux_v2` (harness + taskset), `tarl_rollout_judge`, `tarl_task_rubric_judge`, `tarl_terminal`, `tarl_oracle`. |
| `experiments/` | One folder per run or evaluation (see above). |
| `scripts/` | Environment setup, training-task installation, checkpoint conversion (`save_broadcasts.py`, `dcp_to_hf.py`), training viewer. |
| `runbooks/` | Longer guides: training, evaluation, the Vanillux v2 harness, screening, the training viewer. |
| `tests/` | Unit and integration tests (`just check`, `just check-verifiers`). |
| `third_party/` | Submodules: [`prime-rl`](https://github.com/codezakh/prime-rl) (training backend fork) and [`docker-sandbox-broker`](https://github.com/codezakh/docker-sandbox-broker). |
| `figures/` | Data behind every paper figure and table, and `make_figures.py` to regenerate them. |
| `assets/` | The paper's figures, as reference images for `figures/make_figures.py`. |
| `workspace/` | All generated output (corpora, runs, checkpoints, evaluations). Git-ignored. |

</details>

<details>
<summary><b>Requirements</b></summary>

- Linux x86-64, [uv](https://docs.astral.sh/uv/) **≥ 0.11.1** (it installs Python 3.12), optionally [just](https://github.com/casey/just).
- NVIDIA driver ≥ 580 (or ≥ 570 with `scripts/setup_env.sh cu129`). Versions are locked: torch 2.13.0,
  vLLM 0.28.0, flash-attn 2.8.3, transformers 5.6.2.
- **4B training:** four 48 GB GPUs (RTX 6000 Ada / A6000 / L40S). **27B training:** one node of 8× H100 80 GB.
- **Sandboxes:** a Docker host with plenty of CPU, RAM and fast disk. A 4B run keeps up to ~36
  1-CPU / 2 GB containers in flight.
- **Judge and rubric runs:** an `OPENROUTER_API_KEY` (under \$50 per 100 updates).

</details>

## Citation

```bibtex
@article{khan2026tmin,
  title   = {TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute},
  author  = {Khan, Zaid and Singh, Joykirat and Tian, Runchu and Chen, Justin Chih-Yao and Nambi, Akshay and Lee, Hyunji and Stengel-Eskin, Elias and Bansal, Mohit},
  journal = {arXiv preprint arXiv:2612.04874},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.04874}
}
```

## Acknowledgements

TMin builds on [TMax](https://github.com/hamishivi/tmax) (corpus, objective and evaluation settings),
[prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) and
[verifiers](https://github.com/PrimeIntellect-ai/verifiers) (training backend),
[Harbor](https://github.com/laude-institute/harbor) (task format and evaluation),
[vLLM](https://github.com/vllm-project/vllm), and the [Qwen](https://huggingface.co/Qwen) models.
We thank the authors of Hack-Verifiable TerminalBench, ImpossibleBench, TerminalBench and
OpenThoughts-TBLite for their benchmarks.

## License

Code: [Apache-2.0](LICENSE). Model weights: Apache-2.0, following their Qwen base models. The TMax
environments are governed by their own release's license.
