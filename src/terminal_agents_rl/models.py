"""The policy models we train, and how to name one on the command line.

A run names its policy with a short alias (``qwen3.5-4b``), a Hugging Face repo
id, or a path to a checkpoint from an earlier run. All three resolve to the same
:class:`PolicyModel`, so the rest of the codebase never has to ask which kind of
string it was handed.

The aliases exist because model size forces choices a caller should not have to
remember: whether the base weights have to be quantized, whether vLLM can share
the trainer's GPU or needs one of its own, and how much of a card it may take
there. All three are set by what fits 48 GB, and all three are wrong in a way
that only shows up as an out-of-memory error minutes into a run.
"""

from __future__ import annotations

import enum
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Serving(enum.StrEnum):
    """Where vLLM generates rollouts, relative to the trainer."""

    #: vLLM shares the trainer's GPU and sleeps through the optimizer step.
    COLOCATED = "colocated"
    #: vLLM runs on its own GPU behind a server. Above about 4B parameters the
    #: trainer's weights and vLLM's second copy of them no longer fit one card.
    DEDICATED = "dedicated"


class Tuning(enum.StrEnum):
    """How the trainable parameters relate to the base weights."""

    LORA = "lora"
    #: LoRA on top of 4-bit base weights: the only way the 27B fits one 48GB card.
    QLORA = "qlora"
    FULL = "full"


class PolicyModel(BaseModel):
    """A model a run can start from."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    #: The base weights: a repo id, or a local path to a full model.
    source: str
    params_b: float
    tuning: Tuning
    serving: Serving
    #: Fraction of a GPU vLLM may reserve for rollout weights and KV cache.
    vllm_memory_fraction: float
    #: Longest episode this policy trains on within one 48 GB card, measured in
    #: experiment e0002. Not a guess: the value one step below is what fitted.
    max_context_tokens: int
    #: An existing LoRA adapter to keep training, rather than starting a new one.
    adapter: str | None = None

    @property
    def resumes(self) -> bool:
        """Whether this continues an earlier run's adapter."""
        return self.adapter is not None

    @property
    def label(self) -> str:
        """A filesystem-safe name for run directories."""
        stem = Path(self.adapter or self.source)
        # A checkpoint directory is usually named "final" or "checkpoint-40",
        # which says nothing about which run it came from.
        name = (
            stem.name
            if not self.adapter
            else f"{Path(self.source).name}-{stem.parent.name}-{stem.name}"
        )
        return name.replace("/", "-")


def _qwen(
    size: str,
    params_b: float,
    tuning: Tuning,
    serving: Serving,
    vllm_memory_fraction: float,
    max_context_tokens: int,
) -> tuple[str, PolicyModel]:
    return f"qwen3.5-{size}", PolicyModel(
        source=f"Qwen/Qwen3.5-{size.upper()}",
        params_b=params_b,
        tuning=tuning,
        serving=serving,
        vllm_memory_fraction=vllm_memory_fraction,
        max_context_tokens=max_context_tokens,
    )


#: Preselected policies, smallest first.
#:
#: Three things are encoded here, all set by what fits a 48 GB card. Above about
#: 4B the trainer's weights and vLLM's own second copy of them stop fitting
#: together, so vLLM moves to a GPU of its own. Above 9B the base weights have to
#: be quantized as well. And each policy has a measured ceiling on episode
#: length -- the 2B reaches TMax's full 65,536 on one card, the 27B a
#: sixty-fourth of it -- because activation memory grows with layers times
#: hidden size, so exactly the models with the most capacity have the least room
#: to use it. Experiment e0002 has the measurements.
CATALOG: dict[str, PolicyModel] = dict(
    (
        _qwen("2b", 2.0, Tuning.LORA, Serving.COLOCATED, 0.30, 65_536),
        _qwen("4b", 4.0, Tuning.LORA, Serving.COLOCATED, 0.35, 32_768),
        _qwen("9b", 9.0, Tuning.LORA, Serving.DEDICATED, 0.85, 16_384),
        _qwen("27b", 27.0, Tuning.QLORA, Serving.DEDICATED, 0.90, 8_192),
    )
)


def resolve(reference: str, tuning: Tuning | None = None) -> PolicyModel:
    """Turn a CLI-supplied model reference into a :class:`PolicyModel`.

    Accepts a catalog alias, a Hugging Face repo id, or a path to a checkpoint.

    A checkpoint from an earlier run is a LoRA adapter, not a model: loading the
    directory directly would fail, because the base weights are not in it. The
    adapter records where they came from, so resolving reads that and returns
    both -- the run continues the same adapter instead of starting a new one on
    top of the same base, which is what "resume" has to mean.
    """
    if known := CATALOG.get(reference.lower()):
        return known if tuning is None else known.model_copy(update={"tuning": tuning})

    if base := _adapter_base(reference):
        template = _nearest_catalog_entry(base)
        return template.model_copy(
            update={"source": base, "adapter": reference, "tuning": tuning or template.tuning}
        )

    template = _nearest_catalog_entry(reference)
    return template.model_copy(update={"source": reference, "tuning": tuning or template.tuning})


def _adapter_base(reference: str) -> str | None:
    """The base model a LoRA adapter directory was trained on, if that is what this is."""
    config = Path(reference) / "adapter_config.json"
    if not config.is_file():
        return None
    return json.loads(config.read_text()).get("base_model_name_or_path")


def _nearest_catalog_entry(reference: str) -> PolicyModel:
    """The catalog entry whose alias appears in *reference*, else the smallest one."""
    haystack = reference.lower()
    for alias, model in CATALOG.items():
        size = alias.removeprefix("qwen3.5-")
        if size in haystack:
            return model
    return CATALOG["qwen3.5-2b"]


def aliases() -> list[str]:
    return list(CATALOG)
