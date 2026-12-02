"""Render one TB-Lite and one TB 2.1 config per paper model.

    python experiments/eval_terminalbench/make_configs.py

Every config shares one set of evaluation settings, which match the training harness:
Vanillux v2 with auto-submit and output-marker submission, 65,536-token context, 64 turns,
8,192 tokens per response, temperature 0.7 / top_p 0.95, 120 s per command, each task's own time
limits, three repetitions (seeds 42-44) and 36 concurrent trials on 4 GPUs. Only the model, its
revision, the tokenizer, the serving layout (data parallel 4 for 4B models, tensor parallel 2 x
data parallel 2 for 27B models) and, for 27B models, the chat renderer differ.

The `arm` of each config names its output directory,
`$TARL_WORKSPACE/experiments/eval_terminalbench/{tblite,tb21}/<arm>/runs/`, and is what the
figure scripts read. To evaluate another checkpoint (e.g. a point on a training curve), copy a
config, set `model` to a local `workspace/experiments/<run>/runs/<RUN_ID>/weights/step_N`
directory, and give it a new `arm` (the figure scripts use `<name>_step<N>`).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent

QWEN35_4B = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
QWEN36_27B = ("Qwen/Qwen3.6-27B", "8f33b98937c6031bb49e713dee3e8e185aafd26f")

# Pool-size ablation checkpoints are not released: train them with
# experiments/one_pass_and_pool_size and replace RUN_ID with the run's directory name.
POOL_SIZE = "workspace/experiments/one_pass_and_pool_size/n{label}/runs/RUN_ID/weights/step_100"

# config stem -> (arm, size, model, revision, description)
MODELS = {
    "qwen35_4b": ("qwen35_4b", "4b", *QWEN35_4B, "Untrained Qwen3.5-4B"),
    "tmin_4b": (
        "tmin_4b",
        "4b",
        "joykirat/TMin-4B",
        "main",
        "TMin-4B (the paper's released checkpoint)",
    ),
    "tmin_4b_step200": (
        "tmin_4b_step200",
        "4b",
        "joykirat/TMin-4B",
        "step-200",
        "TMin-4B after 200 updates (revision step-200)",
    ),
    "one_pass_4b": (
        "one_pass_4b",
        "4b",
        "joykirat/Single-Visit-4B",
        "main",
        "Single-Visit-4B (one pass over 6,837 TMax v1.1 tasks)",
    ),
    "tmax_4b_v10": (
        "tmax_4b_v10",
        "4b",
        "allenai/tmax-4b",
        "c733e09b808d837ae7450eccc8cb8dace07316d6",
        "Reference: TMax-4B (TMax v1.0)",
    ),
    "tmax_4b_v11": (
        "tmax_4b_v11",
        "4b",
        "TMaxxx/tmax-4b-v1.1",
        "feba53621c732608db351b7e5d38859a0a0d3160",
        "Reference: released TMax-4B v1.1 (its update 500)",
    ),
    "tmax_4b_v11_step100": (
        "tmax_4b_v11_step100",
        "4b",
        "TMaxxx/tmax-4b-v1.1",
        "b689196f225d37a4d6955bbb6d0d03718b5385b5",
        "Reference: TMax-4B v1.1 at its update 100 (branch step-0100)",
    ),
    "tmax_4b_v11_step200": (
        "tmax_4b_v11_step200",
        "4b",
        "TMaxxx/tmax-4b-v1.1",
        "0dba70d6f2a6c834262d050e178cb61da0ea40f9",
        "Reference: TMax-4B v1.1 at its update 200 (branch step-0200)",
    ),
    # The reward-hacking comparison of Figure 8 (fig:interventions): four 4B policies trained
    # for 100 updates with verifier-only, judge or rubric rewards on TMax-Unhardened, or
    # verifier-only reward on TMax-Hardened.
    "tmin_4b_unhardened_verifier": (
        "tmin_4b_unhardened_verifier",
        "4b",
        "joykirat/TMin-4B-Unhardened-Verifier",
        "main",
        "TMin-4B-Unhardened-Verifier (verifier-only reward on TMax-Unhardened)",
    ),
    "tmin_4b_unhardened_judge": (
        "tmin_4b_unhardened_judge",
        "4b",
        "joykirat/TMin-4B-Unhardened-Judge",
        "main",
        "TMin-4B-Unhardened-Judge (verifier + anti-cheating judge on TMax-Unhardened)",
    ),
    "tmin_4b_unhardened_rubrics": (
        "tmin_4b_unhardened_rubrics",
        "4b",
        "joykirat/TMin-4B-Unhardened-Rubrics",
        "main",
        "TMin-4B-Unhardened-Rubrics (per-task rubric reward on TMax-Unhardened)",
    ),
    "tmin_4b_hardened_verifier": (
        "tmin_4b_hardened_verifier",
        "4b",
        "joykirat/TMin-4B-Hardened-Verifier",
        "main",
        "TMin-4B-Hardened-Verifier (verifier-only reward on TMax-Hardened)",
    ),
    **{
        f"pool_size_n{n}": (
            f"pool_size_n{n}_step100",
            "4b",
            POOL_SIZE.format(label=label),
            "RUN_ID/step_100",
            f"Pool-size ablation: {n} ZPD tasks (one_pass_and_pool_size/configs/rl-n{label}.toml), "
            "update 100",
        )
        for n, label in ((10, "10v11ll"), (25, "25v11ll"), (50, "50v11"), (100, "100v11"))
    },
    "qwen36_27b": ("qwen36_27b", "27b", *QWEN36_27B, "Untrained Qwen3.6-27B"),
    "tmin_27b": ("tmin_27b", "27b", "joykirat/TMin-27B", "main", "TMin-27B"),
    "tmin_27b_judge": (
        "tmin_27b_judge",
        "27b",
        "joykirat/TMin-27B-Judge",
        "main",
        "TMin-27B-Judge",
    ),
    "tmax_27b_v11_step100": (
        "tmax_27b_v11_step100",
        "27b",
        "TMaxxx/tmax-27b-v1.1",
        "d698d36dabb098d8da5755f8266490459efba1a9",
        "Reference: TMax-27B v1.1 at its update 100",
    ),
    "tmax_27b_v11": (
        "tmax_27b_v11",
        "27b",
        "TMaxxx/tmax-27b-v1.1",
        "fab8f4b3e6fa3ad22396e76169bfe1c37bf71622",
        "Reference: released TMax-27B v1.1 (its update 200)",
    ),
}

BENCH_SOURCE = {
    "tblite": """[tblite]
git_url = "https://github.com/open-thoughts/OpenThoughts-TBLite.git"
commit = "f075e463472c7790b85793b392dff1fff20cc0e3"
# Cloned once at this commit into the workspace on first use.
cache = "workspace/corpora/tblite"
""",
    "tb21": """[tb21]
# TerminalBench 2.1 (Hugging Face dataset harborframework/terminal-bench-2.1) at this revision,
# downloaded into the workspace. The 63 tasks are eval_data/terminalbench_safe_lite.txt.
tree = "workspace/corpora/terminal-bench-2.1/tasks"
revision = "3e235dff6880252a587fa479c09bcb1e16edf2eb"
tasks = 63
""",
}
PORT = {"tblite": 18460, "tb21": 18480}
LAYOUT = {  # gpu_count, tensor parallel, data parallel
    "4b": (4, 1, 4),
    "27b": (4, 2, 2),
}
RENDERER_27B = """
[renderer]
# The 27B runs' training renderer: Qwen3.6's chat template with all thinking kept.
name = "qwen3.6"
thinking_retention = "all"
preserve_thinking = true
"""

TEMPLATE = """# {description}.
# Generated by make_configs.py. Paths under workspace/ resolve into TARL_WORKSPACE.

arm = "{arm}"
model = "{model}"
revision = "{revision}"
tokenizer = "{tokenizer}"

repetitions = 3
seed = 42
# Trials run concurrently across the serving replicas. Task time limits are wall-clock, so
# reduce this if host load causes start or time-limit failures (scores are sensitive to it).
concurrency = 36

# Used only for tasks that declare no [agent]/[verifier] timeout (the dev smoke task).
fallback_agent_timeout_sec = 1200
fallback_scoring_timeout_sec = 600

{source}
[server]
gpu_count = {gpus}
tensor_parallel_size = {tp}
data_parallel_size = {dp}
port = {port}
memory_fraction = 0.85
max_sequences = 32
startup_timeout = 2400
tool_parser = "qwen3_xml"
reasoning_parser = "qwen3"
flashinfer_sampler = false

[harness]
# Training's harness settings, from the runs' rl.toml.
id = "tarl-vanillux-v2"
# auto_submit also changes the final-turn and time-warning wording the policy
# was trained on, so it must match training.
auto_submit = true
submission_mode = "output_marker"
model_retries = 4
context_window_tokens = 65536
# Off for evaluation; training warns at 16,384 tokens remaining.
context_warning_tokens = 0
context_response_tokens = 1024
max_steps = 64
final_response_sec = 120
cleanup_reserve_sec = 30
command_overhead_sec = 5
# Earlier TB-Lite evaluations gave each command 120 s (training uses 180 s).
command_timeout_sec = 120
# agent_budget_sec is not set here: run.py derives it per task from the task's
# own [agent].timeout_sec.

[sampling]
# Evaluation sampling (training: 1.0 / 1.0), with training's 8,192 tokens per
# response (max_completion_tokens in rl.toml).
temperature = 0.7
top_p = 0.95
max_tokens = 8192
logprobs = true

[sampling.extra_body]
top_k = -1
min_p = 0.0
return_token_ids = true
"""


def render(bench: str, stem: str) -> str:
    arm, size, model, revision, description = MODELS[stem]
    gpus, tp, dp = LAYOUT[size]
    tokenizer = (QWEN35_4B if size == "4b" else QWEN36_27B)[0]
    if model.startswith(("allenai/", "TMaxxx/")):
        tokenizer = model  # TMax releases are served with their own tokenizer files
    text = TEMPLATE.format(
        description=description,
        arm=arm,
        model=model,
        revision=revision,
        tokenizer=tokenizer,
        source=BENCH_SOURCE[bench],
        gpus=gpus,
        tp=tp,
        dp=dp,
        port=PORT[bench],
    )
    if size == "27b":
        text += RENDERER_27B
    if model.startswith("workspace/"):
        text = text.replace(
            "# Generated by make_configs.py.",
            "# Not released: replace RUN_ID (in model and revision) with your training run's id.\n"
            "# Generated by make_configs.py.",
        )
    return text


def main() -> None:
    for bench in BENCH_SOURCE:
        out = HERE / bench / "configs"
        out.mkdir(parents=True, exist_ok=True)
        for stem in MODELS:
            (out / f"{stem}.toml").write_text(render(bench, stem))
        # A config whose model was renamed or removed here would otherwise linger.
        for stale in sorted(set(out.glob("*.toml")) - {out / f"{stem}.toml" for stem in MODELS}):
            print(f"removing {stale.relative_to(HERE)} (not in MODELS)")
            stale.unlink()


if __name__ == "__main__":
    main()
