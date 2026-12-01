"""Turning a run specification into a running trainer.

One object, :class:`RunSpec`, holds everything that defines a training run, and
one function, :func:`train`, executes it. Everything TRL needs -- the dataset,
the environment factory, the reward function, the LoRA adapter, the batch-size
arithmetic -- is derived from that object rather than assembled at the call
site, so the CLI, a test, and a notebook all configure a run the same way.

Defaults are sized for one node of 48 GB cards. Where that differs from the
published TMax recipe the field says so, because the gap matters when comparing
results: TMax rolls out 8 tasks x 32 samples per step across 32 GPUs, which is
two orders of magnitude more environment time per step than a single node has.
"""

from __future__ import annotations

import enum
import os
import socket
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from terminal_agents_rl import broker, harness, progress, vanillux
from terminal_agents_rl.models import PolicyModel, Serving, Tuning, resolve
from terminal_agents_rl.settings import settings
from terminal_agents_rl.suites import TaskSuite, get


class Algorithm(enum.StrEnum):
    """Which policy-gradient objective to optimize."""

    GRPO = "grpo"
    #: The TMax recipe: a trust region centred on the rollout policy.
    DPPO = "dppo"


class Lora(BaseModel):
    """Low-rank adapter shape. Only the adapter is trained; the base is frozen.

    Thinking Machines' Tinker Cookbook default for Qwen3.5 is rank 32 and alpha
    32. "LoRA Without Regret" (Schulman et al., 2025) shows that rank 1 can
    match a full finetune in the RL settings it tested, but rank 1 is a result,
    not the cookbook's recommended default. This project uses the conservative
    default until its terminal-agent workload has its own rank ablation.

    PEFT applies the adapter with a factor of ``alpha / rank``. Keeping both at
    32 gives the unit scaling used by the cookbook and the article's standard
    parametrization.
    """

    model_config = ConfigDict(frozen=True)

    rank: int = 32
    alpha: int = 32
    dropout: float = 0.0


# Tinker-capacity-equivalent coverage for Qwen3.5's language model. The family
# is vision-capable, so PEFT's `all-linear` also reaches unrelated vision
# matrices; architecture-generic attention lists make the opposite mistake and
# miss the DeltaNet path in 24 of the 4B/9B models' 32 language layers.
QWEN35_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class RunSpec(BaseModel):
    """A complete, reproducible description of one training run."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, protected_namespaces=())

    policy: PolicyModel
    suite: TaskSuite
    algorithm: Algorithm = Algorithm.GRPO

    steps: int = Field(default=200, description="Optimizer steps to run.")
    save_every: int = Field(default=50, description="Steps between checkpoints.")

    # The two sources disagree here, and TMax wins because it is the recipe being
    # ported. "LoRA Without Regret" reports LoRA tolerating large batches less
    # well than a full finetune and recommends an effective batch below 32; the
    # defaults below give exactly 32, and TMax's own shape (32 rollouts x 8
    # prompts) is eight times that. Worth revisiting if the adapter turns out to
    # learn less well than the base recipe should.
    group_size: int = Field(default=8, description="Rollouts per task. TMax uses 32.")
    tasks_per_step: int = Field(
        default=4, description="Distinct tasks per optimizer step. TMax uses 8."
    )
    micro_batch_size: int = Field(default=1, description="Rollouts per device per forward pass.")

    #: Not a speed knob, however tempting. An episode cut off before the agent
    #: issues its submit marker scores zero, which is indistinguishable in the
    #: reward from an agent that could not do the task -- so lowering this to
    #: make a smoke run finish faster silently converts "still working" into
    #: "failed", and the whole batch into a group with no reward variance and no
    #: gradient. It cost a full ladder of runs to notice: a 2B had built the
    #: pipeline, run it to `Accuracy: 0.77`, and was reading back its own output
    #: when turn 6 of 6 ended the episode.
    max_turns: int = Field(default=64, description="Agent tool calls per episode. Matches TMax.")
    max_completion_tokens: int | None = Field(
        default=None,
        description="Generated tokens per episode. Defaults to everything the policy can train on.",
    )
    max_turn_tokens: int = Field(
        default=16_384,
        description="Generated tokens allowed in any single turn. Matches TMax.",
    )
    max_prompt_tokens: int = Field(
        default=4096, description="Room reserved for the task instruction and tools."
    )

    @property
    def completion_budget(self) -> int:
        """Generated tokens allowed per episode.

        Left unset, a run takes everything its policy was measured to handle.
        Guessing low is not the safe option: a truncated episode scores zero and
        is indistinguishable, in the reward, from a genuine failure, so a short
        budget quietly trains the policy on "ran out of room".
        """
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        return self.policy.max_context_tokens - self.max_prompt_tokens

    @model_validator(mode="after")
    def _within_the_measured_ceiling(self) -> RunSpec:
        """Refuse a context this policy was measured not to fit.

        The alternative is an out-of-memory error some minutes into a run, whose
        message points at whatever allocation happened to be last rather than at
        the setting that caused it.
        """
        ceiling = self.policy.max_context_tokens
        if self.context_tokens > ceiling:
            raise ValueError(
                f"{self.context_tokens} tokens of context, but {self.policy.source} was measured to "
                f"train on at most {ceiling} on one 48 GB card (experiment e0002). Lower "
                f"--max-completion-tokens, or shard the policy across more cards."
            )
        return self

    @property
    def context_tokens(self) -> int:
        """Context length vLLM must serve.

        Qwen3.5 advertises a 262k window, and vLLM sizes its KV cache for
        whatever it is told the maximum is. Left alone it reserves tens of
        gigabytes for a context no episode here will ever reach, and then fails
        to start next to a trainer on the same card.
        """
        return self.max_prompt_tokens + self.completion_budget

    epochs_per_batch: int = Field(
        default=1,
        description=(
            "Optimizer passes over each generation batch. Above 1 the policy drifts "
            "from the sampler within a batch, which is the regime DPPO's trust region "
            "exists for. TMax gets the same drift from asynchronous rollouts instead."
        ),
    )

    #: TMax uses 1e-6, but for a *full* finetune of every weight. A LoRA adapter
    #: wants roughly ten times that -- the guide trains its LoRA at 1e-5 against
    #: 1e-6 for the full finetune of the same model, and the ``1/rank`` scaling
    #: makes that optimum close to rank-independent. Carrying TMax's number over
    #: unchanged would have trained this adapter an order of magnitude too slowly,
    #: which reads as "LoRA underperforms" rather than as a wrong learning rate.
    learning_rate: float = 1e-5
    temperature: float = 1.0
    lora: Lora = Lora()

    divergence: str = Field(default="tv", description="DPPO trust region: 'tv' or 'kl'.")
    divergence_threshold: float = Field(default=0.1, description="DPPO trust-region radius.")

    inference_port: int = Field(
        default=8100, description="Port of the vLLM server, for policies that need a dedicated one."
    )

    name: str | None = Field(default=None, description="Run directory name. Derived when omitted.")

    @property
    def run_name(self) -> str:
        return (
            self.name or f"{self.policy.label}-{self.algorithm}-{self.suite.name.replace(':', '-')}"
        )

    @property
    def output_dir(self) -> Path:
        return settings().runs_dir / self.run_name

    @property
    def rollouts_per_step(self) -> int:
        """Episodes generated between optimizer steps -- the cost driver of a run."""
        return self.group_size * self.tasks_per_step

    def accumulation_steps(self, world_size: int = 1) -> int:
        """Micro-batches per optimizer step.

        A GRPO group's advantages are only meaningful relative to each other, so
        the whole generation batch has to land in one update. TRL arranges that
        when its accumulation window and its generation window are the same
        size; anything else quietly turns one group into several small steps.
        """
        per_micro_step = self.micro_batch_size * world_size
        if self.rollouts_per_step % per_micro_step:
            raise ValueError(
                f"{self.rollouts_per_step} rollouts per step do not divide evenly into micro-batches of "
                f"{self.micro_batch_size} across {world_size} process(es)."
            )
        return self.rollouts_per_step // per_micro_step

    def summary(self) -> dict[str, str]:
        """The handful of numbers worth printing before a run starts."""
        return {
            "policy": self.policy.source,
            # Silence here would look identical to starting from scratch, which
            # is the one thing a resumed run must not be confused with.
            "resuming": self.policy.adapter or "no (new adapter)",
            "tuning": str(self.policy.tuning),
            "suite": f"{self.suite.name} ({len(self.suite.tasks)} tasks)",
            "algorithm": str(self.algorithm),
            "rollouts on": (
                "this GPU (vLLM colocated)"
                if self.policy.serving is Serving.COLOCATED
                else f"vLLM server at port {self.inference_port}"
            ),
            "steps": str(self.steps),
            "rollouts/step": f"{self.rollouts_per_step} ({self.tasks_per_step} tasks x {self.group_size})",
            "max turns": str(self.max_turns),
            "epochs/batch": str(self.epochs_per_batch),
            "output": str(self.output_dir),
        }


def build(
    model: str = "qwen3.5-2b",
    suite: str = "dev",
    algorithm: Algorithm | str = Algorithm.GRPO,
    tuning: Tuning | str | None = None,
    **overrides,
) -> RunSpec:
    """Assemble a :class:`RunSpec` from the strings a command line supplies."""
    return RunSpec(
        policy=resolve(model, Tuning(tuning) if tuning else None),
        suite=get(suite),
        algorithm=Algorithm(algorithm),
        **overrides,
    )


def train(spec: RunSpec) -> Path:
    """Run *spec* to completion and return the directory holding its checkpoints."""
    claim_distributed_port()
    # Per-turn visibility into a step. TRL logs only at step boundaries, and a
    # step contains every rollout in the batch, so without this an hour-long
    # step is an hour with nothing to look at.
    os.environ.setdefault(progress.LOG_VARIABLE, str(spec.output_dir / "progress.jsonl"))
    _prefer_expandable_segments()
    require_inference_server(spec)
    trainer = _build_trainer(spec)
    trainer.train()
    trainer.save_model(str(spec.output_dir / "final"))
    return spec.output_dir


def _prefer_expandable_segments() -> None:
    """Ask CUDA's allocator for growable segments before anything touches the GPU.

    Rollouts vary in length by an order of magnitude, so the allocator sees a
    stream of differently-sized blocks and fragments badly: runs die with an
    out-of-memory error while nvidia-smi still shows gigabytes free. The TMax
    launch scripts set this for the same reason. Deliberately `setdefault`, so
    an explicit setting in the environment still wins.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def claim_distributed_port() -> str:
    """Give this run its own torch.distributed rendezvous port.

    Torch defaults every job to port 29500, so a second run on the same machine
    dies with EADDRINUSE before it loads a single weight -- which is exactly what
    a researcher does when comparing two configurations side by side. A real
    launcher (torchrun, accelerate) sets ``MASTER_PORT`` itself; we only fill the
    gap when nothing has.
    """
    if port := os.environ.get("MASTER_PORT"):
        return port
    with socket.socket() as probe:
        probe.bind(("", 0))
        os.environ["MASTER_PORT"] = str(probe.getsockname()[1])
    return os.environ["MASTER_PORT"]


def _build_trainer(spec: RunSpec):
    # Imported here, not at module scope: loading TRL and vLLM costs several
    # seconds and a CUDA context, which `terminal-agent doctor` should not pay.
    from terminal_agents_rl.dppo import DPPOTrainer
    from terminal_agents_rl.grpo import ChunkedGRPOTrainer

    harbor = _harbor_spec(spec)
    trainer_cls = DPPOTrainer if spec.algorithm is Algorithm.DPPO else ChunkedGRPOTrainer
    model, lora = _policy(spec)
    trainer = trainer_cls(
        model=model,
        args=_trainer_config(spec),
        train_dataset=_dataset(harbor),
        environment_factory=harbor.environment_factory,
        reward_funcs=harbor.reward_funcs,
        peft_config=lora,
    )
    return _split_the_generation_budget(trainer, spec)


def _split_the_generation_budget(trainer, spec: RunSpec):
    """Give a single turn a smaller ceiling than the whole episode.

    TMax caps generation twice -- ``--response_length 65536`` for the episode and
    ``--per_turn_max_tokens 16384`` for any one turn -- and TRL has one number
    for both. It hands ``max_completion_length`` to vLLM as the per-call
    ``max_new_tokens`` *and* checks the running total against it, so a single
    turn is free to spend the entire episode. At a 2B's full context that is one
    turn of 61,440 tokens, which is the likeliest reason the first long-context
    run took minutes per turn where the same policy at 4,096 took seconds.

    The two readings happen at different times, which is the whole trick: the
    per-call ceiling is baked into the inference client while the trainer is
    being constructed, and the budget check reads the attribute again during the
    rollout. So the trainer is built with the turn cap and then told the
    episode's real budget, and each number lands where it belongs. No patching,
    but it does depend on that ordering, which is why it lives in one named
    function with this note rather than as two lines in the middle of a builder.
    """
    trainer.max_completion_length = spec.completion_budget
    return trainer


def _policy(spec: RunSpec):
    """The model to train, and the adapter configuration to attach to it.

    In the simple case TRL is handed a name and loads the weights itself. Two
    cases need the model built here first: quantized base weights, and an
    adapter from an earlier run that has to be reattached rather than replaced.
    """
    if _trl_loads_the_model(spec):
        return spec.policy.source, _lora_config(spec)

    base = _load_base(spec)
    if not spec.policy.resumes:
        return base, _lora_config(spec)

    from peft import PeftModel

    # Handing TRL a fresh LoRA configuration here would train a *second* adapter
    # on the same base and silently discard everything the earlier run learned.
    return PeftModel.from_pretrained(base, spec.policy.adapter, is_trainable=True), None


def _trl_loads_the_model(spec: RunSpec) -> bool:
    """Whether TRL loads the weights itself, rather than being handed a model.

    It cannot when the base must be quantized or an existing adapter reattached,
    and the distinction decides which loading options are ours to set and which
    TRL would ignore.
    """
    return not (spec.policy.resumes or spec.policy.tuning is Tuning.QLORA)


def _load_base(spec: RunSpec):
    """Load the base weights the way TRL would, quantizing them when asked.

    TRL's own loader, not `AutoModelForCausalLM`: Qwen3.5 checkpoints declare a
    multimodal architecture, and the causal-LM auto class produces a differently
    shaped module tree, so an adapter's saved target names match nothing.
    """
    from trl.trainer.utils import create_model_from_path

    return create_model_from_path(spec.policy.source, dtype="bfloat16", **_quantization(spec))


def _quantization(spec: RunSpec) -> dict:
    """4-bit base weights for QLoRA, nothing otherwise.

    NF4 with double quantization and a bfloat16 compute dtype is the standard
    QLoRA configuration; it is what makes a 27B policy fit one 48 GB card at all.
    """
    if spec.policy.tuning is not Tuning.QLORA:
        return {}

    import torch
    from transformers import BitsAndBytesConfig

    return {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    }


def _inference_settings(spec: RunSpec) -> dict:
    """Where vLLM runs, and what it may take there.

    A small policy shares the trainer's card and sleeps through the optimizer
    step. A large one cannot: vLLM keeps its own copy of the weights, so a 9B
    would need both copies plus a KV cache in 48 GB. Those get a server on a
    separate GPU, started with `terminal-agent serve`.
    """
    if spec.policy.serving is Serving.COLOCATED:
        return dict(
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=spec.policy.vllm_memory_fraction,
            vllm_enable_sleep_mode=True,
        )
    return dict(
        vllm_mode="server", vllm_server_host="127.0.0.1", vllm_server_port=spec.inference_port
    )


def require_inference_server(spec: RunSpec) -> None:
    """Fail before loading any weights if the policy's vLLM server is not up.

    Starting and supervising the server from here would be more convenient and
    much worse: a training run that dies leaves an orphaned server holding a
    whole GPU, which is exactly the failure this project keeps hitting. Better
    to say plainly what to run.
    """
    if spec.policy.serving is Serving.COLOCATED:
        return
    import httpx

    url = f"http://127.0.0.1:{spec.inference_port}/health"
    try:
        httpx.get(url, timeout=5.0, follow_redirects=True).raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"{spec.policy.source} needs a vLLM server on its own GPU, and nothing answered {url} ({exc}).\n"
            f"Start one on a free card first:\n\n"
            f"    nvidia-smi                            # find a card\n"
            f"    terminal-agent serve --model {spec.policy.source} "
            f"--device <n> --port {spec.inference_port}\n"
        ) from exc


def _harbor_spec(spec: RunSpec):
    from trl.experimental.harbor import HarborSpec

    return HarborSpec(
        spec.suite.root,
        agent=harness.TerminalAgentEnv,
        environment_type=broker.register(),
        indices=spec.suite.indices,
    )


def _dataset(harbor):
    """Harbor's task rows, with the harness's system prompt prepended to each.

    ``HarborSpec`` emits an empty user turn that the environment fills in at
    reset; the system turn is the harness's contract with the model and has to
    be added here, where the tokenizer's chat template will see it.
    """
    return harbor.train_dataset.map(
        lambda row: {
            "prompt": [{"role": "system", "content": vanillux.SYSTEM_PROMPT}, *row["prompt"]]
        }
    )


def _lora_config(spec: RunSpec):
    from peft import LoraConfig

    if spec.policy.tuning is Tuning.FULL:
        return None
    return LoraConfig(
        r=spec.lora.rank,
        lora_alpha=spec.lora.alpha,
        lora_dropout=spec.lora.dropout,
        target_modules=list(QWEN35_LORA_TARGET_MODULES),
        task_type="CAUSAL_LM",
    )


def _trainer_config(spec: RunSpec):
    """Map the run specification onto TRL's configuration.

    vLLM runs colocated with the trainer on the same card, so it is put to sleep
    during the optimizer step: it hands its weights and KV cache back for the
    duration and reclaims them for the next rollout. Without that, a 4B policy
    and its own inference engine do not both fit in 48 GB once the LM head has
    to materialise logits over a 150k vocabulary. The cost is a host-device
    transfer between generation and training.

    The policy's weights are loaded in bfloat16, not just autocast to it: TRL's
    default is float32, which triples what the parameters alone cost.

    ``vllm_max_model_length`` is pinned to what the run can actually generate
    rather than to the model's advertised window, so vLLM's KV cache stays
    proportional to the episodes instead of to Qwen3.5's 262k context.

    ``generation_batch_size`` and ``gradient_accumulation_steps`` are set to the
    same window on purpose: one generation of ``rollouts_per_step`` episodes
    becomes exactly one optimizer step. Setting only the former lets TRL infer
    an accumulation window of 1 and spend the group one rollout at a time.

    Three settings carry the TMax recipe and are not defaults:
    ``beta=0`` (no KL to a reference policy), ``scale_rewards="none"``
    (centre advantages within a group but do not divide by their standard
    deviation, which would reweight by task difficulty), and disabling TRL's
    own vLLM importance-sampling correction, which DPPO replaces.
    """
    from terminal_agents_rl.dppo import DPPOConfig

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    shared = dict(
        **_inference_settings(spec),
        output_dir=str(spec.output_dir),
        run_name=spec.run_name,
        num_generations=spec.group_size,
        generation_batch_size=spec.rollouts_per_step,
        gradient_accumulation_steps=spec.accumulation_steps(world_size),
        per_device_train_batch_size=spec.micro_batch_size,
        max_steps=spec.steps,
        num_iterations=spec.epochs_per_batch,
        save_strategy="steps",
        save_steps=spec.save_every,
        # The *turn* ceiling, not the episode's: see `_split_the_generation_budget`,
        # which restores the episode budget once the client has been built with this.
        max_completion_length=min(spec.max_turn_tokens, spec.completion_budget),
        max_tool_calling_iterations=spec.max_turns,
        # Torch aborts a run when a collective waits longer than this, and 30
        # minutes -- its default -- is not enough for agentic rollouts. Episodes
        # here vary by more than an order of magnitude: 64 turns of container
        # work, each command allowed 180 seconds. One rank finishing its group
        # early then waits at the next all-gather for however long the slowest
        # episode on another rank takes, and the NCCL watchdog kills the run
        # rather than the run being stuck. A two-GPU run died exactly this way
        # after 1,800,068 ms in `_ALLGATHER_BASE`. The ceiling below is above the
        # worst case a single episode can reach.
        ddp_timeout=spec.max_turns * harness.TerminalAgentEnv.command_timeout_sec,
        vllm_max_model_length=spec.context_tokens,
        temperature=spec.temperature,
        learning_rate=spec.learning_rate,
        lr_scheduler_type="constant",
        beta=0.0,
        scale_rewards="none",
        use_vllm=True,
        gradient_checkpointing=True,
        bf16=True,
        # `bf16=True` only selects mixed-precision autocast; TRL still loads the
        # weights themselves in float32 unless told otherwise. For a 9B that is
        # 36 GB of parameters before a single activation, which is what put the
        # trainer over a 48 GB card. Only meaningful when TRL is the one loading:
        # the quantized and resumed paths build the model here, already in
        # bfloat16, and TRL warns that it is ignoring the setting.
        model_init_kwargs={"dtype": "bfloat16"} if _trl_loads_the_model(spec) else None,
        log_completions=True,
        logging_steps=1,
        report_to=["trackio"],
    )
    if spec.algorithm is Algorithm.DPPO:
        return DPPOConfig(
            divergence=spec.divergence, divergence_threshold=spec.divergence_threshold, **shared
        )

    from trl import GRPOConfig

    return GRPOConfig(vllm_importance_sampling_correction=False, **shared)
