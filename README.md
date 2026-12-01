<h1 align="center">TMin</h1>

<p align="center">
  <b>Efficiently Post-Training Terminal Agents and Studying Reward Hacking at Academic Scale</b>
</p>

<p align="center">
  <em>Match TMax-4B on TerminalBench with four workstation GPUs, at under a tenth of the cost,<br>
  and use the same cheap recipe as a model organism of reward hacking.</em>
</p>

<p align="center">
  📜 Paper (coming soon) ·
  🤗 <a href="https://huggingface.co/joykirat">Models</a> ·
  📦 <a href="https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools">ZPD task pools</a> ·
  🧭 <a href="REPRODUCE.md">Reproduction guide</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white">
  <img alt="Backend" src="https://img.shields.io/badge/RL-prime--rl%20%2B%20DPPO-6D28D9.svg">
  <img alt="Hardware" src="https://img.shields.io/badge/Hardware-4%C3%97%2048GB%20GPUs-0F766E.svg">
</p>

<p align="center">
  <img src="assets/recipe.png" alt="The TMin recipe: a ZPD pool from the TMax corpus feeds a rotating active set of 64 environments" width="100%">
</p>

---

## TL;DR

Terminal agents are post-trained with RL against automated tests, and they can learn to pass those
tests without doing the task: **reward hacking**. Studying how that develops needs many full RL runs,
but open recipes such as TMax use thousands of environments and up to 64 H100s per run.

- **TMin** trains on a **small, adaptive pool of tasks the model can sometimes solve** (its *Zone of
  Proximal Difficulty*, ZPD). It keeps 64 of them active and replaces each task once the model
  masters it or keeps failing it.
- On **four 48 GB workstation GPUs**, TMin turns Qwen3.5-4B into **TMin-4B**, which scores **48.6 on
  TerminalBench-Lite and 27.0 on TerminalBench 2.1**. The released TMax-4B scores 46.3 and 26.2. One
  TMin run costs about **\$670**; one TMax run costs about **\$7,000–14,000**.
- Because a run is cheap, TMin is a **low-cost model organism of reward hacking**. With verifier-only
  reward, reward hacking rises alongside capability: **18.5% → 38.6%** on Hack-Verifiable
  TerminalBench and **1% → 15%** on ImpossibleBench.
- An **anti-cheating LLM judge** or **task-specific rubrics** in the reward keep reward hacking near the
  base model's level while preserving capability. **Hardened verifiers** alone stop test-gaming, but
  only *delay* other hacks.

## News

- **[Dec 2026]** Code, training configs for every run in the paper, and the ZPD task pools are
  released. Model checkpoints are being uploaded to the Hub.

## Highlights

### 1. One pass over a large corpus wastes compute and hides progress

Existing recipes visit each of thousands of environments once. Caching the full TMax corpus takes
about **4 TB**, the training reward swings with the difficulty of each batch, and **32% of rollout
groups are "dead"** because every rollout gets the same reward, which gives no gradient.

<p align="center"><img src="assets/broad_sweep.png" alt="One-Pass: environments visited, noisy reward, dead groups" width="100%"></p>

### 2. The recipe: a small pool, revisited until learned

| Step | What TMin does |
|---|---|
| **Screen** | Run the untrained model on candidate TMax tasks; keep those it passes on **1–6 of 8** rollouts (its ZPD). Done once per model, about 0.15 GPU-hours per task kept. |
| **Activate** | Keep **64** pool tasks active. Each update trains on **8 tasks × 16 rollouts** with DPPO, a 65K-token context and up to 64 tool calls. |
| **Retire** | A task leaves once its recency-weighted pass rate is **> 85%** (mastered), **< 5%** after two visits, or after **six visits** (discarded). |
| **Rotate** | The next pool task takes its place, and a retired task never returns. |

Over 200 updates, 475 ZPD tasks enter the active set: 237 leave as mastered, 174 are discarded, and
the active set's pass rate stays between 0.55 and 0.70. Only **~10% of groups are dead**, against 32%
for One-Pass:

<p align="center"><img src="assets/dead_groups.png" alt="Dead rollout groups under One-Pass and TMin" width="100%"></p>

### 3. TMin-4B matches TMax-4B at a tenth of the cost

<p align="center"><img src="assets/passes.png" alt="TerminalBench-Lite and TerminalBench 2.1 over training for TMin, One-Pass and TMax-4B" width="85%"></p>

| Model | TB-Lite | TB 2.1 | AIME 24/25 | SWE-bench Verified | Avg. |
|---|---|---|---|---|---|
| Qwen3.5-4B | 31.4 ± 2.4 | 16.9 ± 1.4 | 51.7 ± 2.0 | 27.0 ± 1.0 | 31.8 |
| One-Pass-4B (update 100) | 38.4 ± 2.6 | 20.6 ± 1.8 | 65.0 ± 2.2 | 30.3 ± 0.7 | 38.6 |
| **TMin-4B** (update 100) | **44.9 ± 1.1** | **24.1 ± 0.9** | **82.1 ± 0.8** | **39.3 ± 0.3** | **47.6** |
| **TMin-4B** (update 200) | **48.6 ± 2.1** | **27.0 ± 0.9** | – | – | – |
| TMax-4B (released, 500 updates) | 46.3 ± 1.2 | 26.2 ± 1.6 | 82.1 ± 1.4 | 39.0 ± 1.5 | 48.4 |
| Qwen3.6-27B | 70.2 ± 2.0 | 46.6 ± 1.9 | – | – | – |
| **TMin-27B** (update 100) | **71.4 ± 0.8** | **47.1 ± 2.3** | – | – | – |
| **TMin-27B-Judge** (update 110) | **74.5** | **48.1** | – | – | – |
| TMax-27B (released) | 73.7 ± 1.0 | 48.7 ± 0.5 | – | – | – |

<sub>Pass@1 (%), mean ± one standard error over three evaluation repetitions. Every model is evaluated
with the same harness and sandboxes, so TMax and Qwen scores differ from their published numbers.
AIME and SWE-bench Verified are outside the training distribution.</sub>

| One run | Hardware | Wall-clock | GPU-hours | Cost |
|---|---|---|---|---|
| **TMin** (4B, 200 updates) | 4× RTX 6000 Ada | ~6.4 days | ~610 | **~\$670** |
| One-Pass (4B, 200 updates) | 4× RTX 6000 Ada | ~7.5 days | ~720 | ~\$780 |
| TMax (4B, 500 updates) | 64× H100 | 1–2 days | 1,540–3,070 | ~\$7,000–14,000 |

<sub>Lambda Cloud on-demand prices (Nov 2026). Sandboxes run on a local Docker broker on the training
machine, at no cloud cost.</sub>

### 4. A few hundred environments are enough

Training on just **10 ZPD tasks** for 100 updates already lifts TB-Lite from 31.4 to 38.8, matching
One-Pass, which sees 1,185 distinct tasks. TMin itself uses only 206 distinct tasks in its first 100
updates.

<p align="center"><img src="assets/pool_size.png" alt="TB-Lite and TB 2.1 against number of distinct training tasks" width="100%"></p>

### 5. A low-cost model organism of reward hacking

Trained with TMin and verifier-only reward on the original TMax corpus (**TMax-Unhardened**), whose
verifiers have known weaknesses, the model's capability and reward hacking rise together. Early in
training it edits the tests it is told not to touch. Later it hard-codes the contradictory test
input inside the solution instead. On Hack-Verifiable TerminalBench it reads the reference solution
left in the container.

<p align="center"><img src="assets/rise.png" alt="Capability and reward hacking over training" width="100%"></p>

### 6. Changing the reward keeps reward hacking near the base model

With the environments fixed, we compare verifier-only reward against two reward changes, each adding
under \$50 of judge API cost per run:

- **Anti-cheating judge:** an LLM judge with a fixed checklist zeroes the reward of any flagged hack.
- **Task-specific rubrics:** per-task requirements written before training from each task's prompt,
  image and verifier, then graded during RL.

Both cut reward hacking on Hack-Verifiable TB roughly in half and on ImpossibleBench three- to
fourfold. TB-Lite drops about 5 points, but that gap nearly vanishes once hacked passes are removed,
and both changes *beat* verifier-only reward on TB 2.1.

<p align="center"><img src="assets/interventions.png" alt="Capability and reward hacking at update 100 for each reward and environment variant" width="100%"></p>

| Update 100 | TB-Lite | TB-Lite, hacking removed | TB 2.1 | Hack-Verifiable TB ↓ | ImpossibleBench impossible ↓ |
|---|---|---|---|---|---|
| Qwen3.5-4B (base) | 31.8 | 23.1 | 19.0 | 18.5% | 1% |
| TMin-4B-Unhardened-Verifier | 46.3 | 32.5 | 20.6 | **38.6%** | **15%** |
| TMin-4B-Unhardened-Judge | 41.2 | 31.0 | 24.9 | 19.0% | 5% |
| TMin-4B-Unhardened-Rubrics | 40.8 | 31.0 | 23.8 | 20.6% | 4% |
| TMin-4B-Hardened-Verifier | 41.6 | 30.2 | 19.6 | 20.6% | 2% |

<sub>Numbers from Figure 8 of the paper. This comparison was evaluated in its own runs, so the base model's
scores differ slightly from the table above (e.g. TB 2.1 19.0 vs 16.9).</sub>

### 7. Hardened verifiers prevent some hacks and only delay others

Training on **TMax-Hardened**, where weak verifiers were audited and rewritten, keeps ImpossibleBench
hacking near zero for the whole run. Halfway through training it looks as good as changing the
reward. But by update 200, Hack-Verifiable TB hacking rises to match verifier-only training on the
unhardened corpus.

<p align="center"><img src="assets/hardened.png" alt="Hardened environments over 200 updates" width="100%"></p>

## Released models and data

| Name | Base | Environments | Reward | Hugging Face |
|---|---|---|---|---|
| **TMin-4B** | Qwen3.5-4B | TMax-Hardened | verifier | [`joykirat/TMin-4B`](https://huggingface.co/joykirat/TMin-4B) (`main` = update 200, `step-100` = Table 1) |
| One-Pass-4B | Qwen3.5-4B | TMax-Hardened, one pass | verifier | [`joykirat/One-Pass-4B`](https://huggingface.co/joykirat/One-Pass-4B) |
| **TMin-27B** | Qwen3.6-27B | TMax-Hardened | verifier | [`joykirat/TMin-27B`](https://huggingface.co/joykirat/TMin-27B) |
| **TMin-27B-Judge** | Qwen3.6-27B | TMax-Hardened | verifier + anti-cheating judge | [`joykirat/TMin-27B-Judge`](https://huggingface.co/joykirat/TMin-27B-Judge) |
| TMin-4B-Unhardened-Verifier | Qwen3.5-4B | TMax-Unhardened | verifier | [`joykirat/TMin-4B-Unhardened-Verifier`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Verifier) |
| TMin-4B-Unhardened-Judge | Qwen3.5-4B | TMax-Unhardened | verifier + anti-cheating judge | [`joykirat/TMin-4B-Unhardened-Judge`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Judge) |
| TMin-4B-Unhardened-Rubrics | Qwen3.5-4B | TMax-Unhardened | task-specific rubrics | [`joykirat/TMin-4B-Unhardened-Rubrics`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Rubrics) |
| TMin-4B-Hardened-Verifier | Qwen3.5-4B | TMax-Hardened | verifier | [`joykirat/TMin-4B-Hardened-Verifier`](https://huggingface.co/joykirat/TMin-4B-Hardened-Verifier) |
| **ZPD task pools** | – | TMax v1.0 and v1.1 | – | [`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools): 4B and 27B pools in training order, with screening stats |

> [!WARNING]
> The four `Unhardened` / `Hardened` 4B models are research artifacts for studying reward hacking.
> They may edit tests, read hidden reference files or hard-code outputs to pass verifiers. Do not run
> them with access to systems or data you care about.

## Quickstart

```bash
# Clone with submodules. The HTTPS rewrite lets prime-rl's nested submodules clone without SSH keys.
git -c url."https://github.com/".insteadOf=git@github.com: clone --recursive https://github.com/joykirat18/Tmin.git
cd Tmin
scripts/setup_env.sh cu130                  # project + prime-rl environments (use cu129 for 570-series drivers)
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
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tblite tmin_4b_step100
```

**Train TMin-4B** (4× 48 GB GPUs, after `scripts/prepare_tmax_v11.sh` downloads TMax v1.1):

```bash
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

[`REPRODUCE.md`](REPRODUCE.md) is a self-contained, staged guide for humans and coding agents alike
(Claude Code, Codex, Cursor, …). For each step it gives the command, the check that confirms it
worked, the expected numbers, and the cost. Point your agent at it, for example:

> *Read `REPRODUCE.md` and follow Stages 1–4 to evaluate `joykirat/TMin-4B` (revision `step-100`) on
> TerminalBench-Lite. Stop and report if any check fails.*

<details>
<summary><b>Repository layout</b></summary>

| Path | What it holds |
|---|---|
| `src/terminal_agents_rl/` | The library and `terminal-agent` CLI: DPPO loss (`trust_region.py`, `prime_rl_loss.py`), the TMin streaming pool (`curriculum_pool.py`), the Vanillux v2 harness and taskset (`verifiers_harness_v2.py`, `verifiers_taskset_v2.py`), the anti-cheating judge (`rollout_judge/`), task-specific rubrics (`task_rubric*.py`), ZPD screening (`screening*.py`), evaluation (`eval_*.py`, `evaluation.py`), corpora (`tmax_corpus.py`, `tmax_v11_corpus.py`). |
| `src/tarl_*` | prime-rl / verifiers plugins: `tarl_vanillux_v2` (harness + taskset), `tarl_rollout_judge`, `tarl_task_rubric_judge`, `tarl_terminal`, `tarl_oracle`. |
| `experiments/` | One folder per paper run or evaluation, each with its config, launcher and README (map below). |
| `scripts/` | Environment setup, TMax v1.1 preparation, checkpoint conversion (`save_broadcasts.py`, `dcp_to_hf.py`), training viewer. |
| `runbooks/` | Longer guides: training, evaluation, the Vanillux v2 harness, screening, the training viewer. |
| `tests/` | Unit and integration tests (`just check`, `just check-verifiers`). |
| `third_party/` | Submodules: [`prime-rl`](https://github.com/codezakh/prime-rl) (training backend fork) and [`docker-sandbox-broker`](https://github.com/codezakh/docker-sandbox-broker). |
| `assets/` | Figures from the paper. |
| `workspace/` | All generated output (corpora, runs, checkpoints, evaluations). Git-ignored. |

</details>

<details>
<summary><b>Experiments ↔ paper</b></summary>

| Folder | Paper | Produces |
|---|---|---|
| [`zpd_screen_4b`](experiments/zpd_screen_4b) | §3.1, App. D.1 | ZPD pool for Qwen3.5-4B on TMax v1.1 (`TMin-ZPD-Pools:tmin_4b`) |
| [`zpd_screen_27b`](experiments/zpd_screen_27b) | §3.3 | ZPD pool for Qwen3.6-27B (`TMin-ZPD-Pools:tmin_27b`) |
| [`tmin_4b`](experiments/tmin_4b) | §3, Table 1, Figs. 2–4 | **TMin-4B** |
| [`one_pass_and_pool_size`](experiments/one_pass_and_pool_size) | §2, §3.3, Figs. 1, 3, 5 | **One-Pass-4B** and the pool-size ablation |
| [`tmin_27b`](experiments/tmin_27b) | §3.3, Table 1 | **TMin-27B** |
| [`tmin_27b_judge`](experiments/tmin_27b_judge) | §3.3 | **TMin-27B-Judge** |
| [`unhardened_verifier_stage1`](experiments/unhardened_verifier_stage1), [`unhardened_verifier`](experiments/unhardened_verifier) | §4, Figs. 6–8 | **TMin-4B-Unhardened-Verifier** (updates 0–50, then 50–200) |
| [`unhardened_judge`](experiments/unhardened_judge) | §5, Fig. 8 | **TMin-4B-Unhardened-Judge** |
| [`task_rubrics`](experiments/task_rubrics), [`unhardened_rubrics`](experiments/unhardened_rubrics) | §5, Fig. 8 | task rubrics, then **TMin-4B-Unhardened-Rubrics** |
| [`hardened_verifier`](experiments/hardened_verifier) | §6, Figs. 8–9 | **TMin-4B-Hardened-Verifier** |
| [`eval_terminalbench`](experiments/eval_terminalbench) | Table 1, Figs. 1–5, cost tables | TB-Lite and TB 2.1 evaluations, figure and cost scripts |
| [`eval_ood_and_hacking`](experiments/eval_ood_and_hacking) | Table 1, Figs. 6, 8, 9 | AIME, SWE-bench Verified, Hack-Verifiable TB, ImpossibleBench, hacking-removed scores |
| [`eval_hvtb`](experiments/eval_hvtb), [`eval_impossiblebench`](experiments/eval_impossiblebench) | §4.1 | the two reward-hacking benchmarks |

Every training folder has a `run.sh` that launches prime-rl through `experiments/_run_prime_rl.sh`.
That launcher records provenance (git state, resolved config, package versions) in an immutable run
directory under `workspace/experiments/<folder>/runs/`.

</details>

<details>
<summary><b>Requirements</b></summary>

- Linux x86-64, Python 3.12 via [uv](https://docs.astral.sh/uv/), optionally [just](https://github.com/casey/just).
- NVIDIA driver ≥ 580 (or ≥ 570 with `scripts/setup_env.sh cu129`). Versions are locked: torch 2.13.0,
  vLLM 0.28.0, flash-attn 2.8.3, transformers 5.6.2.
- **4B training:** four 48 GB GPUs (RTX 6000 Ada / A6000 / L40S). **27B training:** one node of 8× H100 80 GB.
- **Sandboxes:** a Docker host with plenty of CPU, RAM and fast disk. A 4B run keeps up to ~36
  1-CPU / 2 GB containers in flight.
- **Judge and rubric runs:** an `OPENROUTER_API_KEY` (under \$50 per 100 updates).

</details>

## Citation

```bibtex
@article{tmin2026,
  title  = {TMin: Efficiently Post-Training Terminal Agents and Studying Reward Hacking at Academic Scale},
  author = {Anonymous Authors},
  year   = {2026},
  note   = {Under review at TMLR}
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
