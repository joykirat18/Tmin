# Evaluating terminal agents

The paper's evaluations live in three experiment folders. Each has one TOML config per model and
a `run_one.sh` launcher:

| Folder | Benchmarks |
|---|---|
| [`experiments/eval_terminalbench`](../experiments/eval_terminalbench/README.md) | TerminalBench-Lite (85 tasks), TerminalBench 2.1 (the 63 of 89 tasks that run in our sandboxes) |
| [`experiments/eval_ood_and_hacking`](../experiments/eval_ood_and_hacking/README.md) | AIME 24/25, SWE-bench Verified, Hack-Verifiable TerminalBench, ImpossibleBench (LiveCodeBench split), and "hacking removed" re-scoring with the LLM judge |
| [`experiments/eval_hvtb`](../experiments/eval_hvtb/README.md), [`experiments/eval_impossiblebench`](../experiments/eval_impossiblebench/README.md) | how the two reward-hacking benchmarks are built and scored |

```bash
export DSB_URL=... DSB_AUTH_TOKEN=...            # the sandbox broker
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tblite tmin_4b_step100
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_ood_and_hacking/run_one.sh hvtb tmin_4b_step100
```

A config names a Hugging Face model and revision (e.g. `joykirat/TMin-4B` at `step-100`) or a local
`workspace/.../weights/step_N` directory. To evaluate another checkpoint, copy a config and change
`model`, `revision` and the arm name; keep every other setting so the numbers are comparable.

## Settings

The agent is the training harness (Vanillux v2: one persistent `bash` tool, middle-elided
observations, auto-submission), with the TMax evaluation settings:

- 64 turns and a 65,536-token context. Before every generation the harness measures the fully
  rendered prompt and caps generation to the remaining space; histories are never shortened
  silently;
- temperature 0.7, top-p 0.95, up to 8,192 tokens per response, 120 s per command;
- each task's own agent and verifier time limits (wall-clock, so slow hosts score lower);
- three independent repetitions with different seeds. Pass@1 is the mean over repetitions, and the
  error bars are one standard error.

The model is served by vLLM on the GPUs in `CUDA_VISIBLE_DEVICES`. Every committed config uses 4:
data parallel 4 for 4B models, and tensor parallel 2 × data parallel 2 on 80 GB cards for 27B. If a
`gpu-alloc` GPU scheduler is installed, the server borrows its GPUs through it instead.

TB-Lite means `openthoughts-tblite@2.0` at commit `f075e463472c7790b85793b392dff1fff20cc0e3`, with
the reference repository's 15 exclusions. The checked-in manifest
(`src/terminal_agents_rl/eval_data/`) names the 85 selected tasks explicitly, so a registry update
cannot change the selection.

## What a run records

Every invocation claims a new directory under `workspace/experiments/<eval folder>/`:

- `run.json`: status, git state, resolved settings, input revisions, package versions, argv;
- `source.tar.gz`: the library and lockfile, including uncommitted edits;
- `server-worker.json` and `server.log`: the GPU assignment, vLLM command and logs;
- `jobs/repeat-N/`: Harbor's per-trial results and agent trajectories;
- `summary.json`: each repetition and their mean, written only when every expected trial has a
  verdict. `uv run terminal-agent eval-report RUN_DIR` reads partial progress.

The configs use FlashInfer's sampler only where `server.flashinfer_sampler = true`. It
JIT-compiles kernels and needs `CUDA_HOME` pointing at a CUDA 13.0 toolkit with `nvcc` and cuRAND
headers. Set it to `false` to use vLLM's PyTorch sampler instead.

Stop a run with Ctrl-C or SIGTERM and let Harbor clean up in-flight trials. Then check
`uv run terminal-agent sandboxes` for leftovers.
