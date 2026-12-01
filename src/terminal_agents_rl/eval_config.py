"""One declarative specification for a broker-backed evaluation."""

import json
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AgentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # TMax evaluation defaults: 64 steps, 16K tokens/turn, temperature .7, top-p .95.
    max_steps: int = Field(default=64, ge=1)
    max_tokens: int = Field(default=16384, ge=1)
    context_length: int = Field(default=65536, ge=1024)
    temperature: float = Field(default=0.7, ge=0)
    top_p: float = Field(default=0.95, gt=0, le=1)
    command_timeout: int = Field(default=120, ge=1)
    request_timeout: int = Field(default=600, ge=1)
    enable_thinking: bool = True

    @model_validator(mode="after")
    def token_budget_fits(self):
        if self.max_tokens >= self.context_length:
            raise ValueError("max_tokens must be smaller than context_length")
        return self


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpu_count: int = Field(default=1, ge=1)
    tensor_parallel_size: int | None = Field(default=None, ge=1)
    data_parallel_size: int = Field(default=1, ge=1)
    port: int = Field(default=18100, ge=1024, le=65535)
    memory_fraction: float = Field(default=0.85, gt=0, lt=1)
    max_sequences: int = Field(default=4, ge=1)
    startup_timeout: int = Field(default=2400, ge=1)
    tool_parser: str = "qwen3_xml"
    reasoning_parser: str = "qwen3"
    flashinfer_sampler: bool = True

    @model_validator(mode="after")
    def parallelism_fits_gpus(self):
        if self.gpu_count % self.data_parallel_size:
            raise ValueError("gpu_count must be divisible by data_parallel_size")
        if self.tensor_parallel_size is not None and (
            self.tensor_parallel_size * self.data_parallel_size != self.gpu_count
        ):
            raise ValueError("tensor_parallel_size * data_parallel_size must equal gpu_count")
        return self

    @property
    def resolved_tensor_parallel_size(self) -> int:
        """Preserve gpu_count-as-TP for old configs while allowing replicated serving."""
        return self.tensor_parallel_size or self.gpu_count // self.data_parallel_size


class EvalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    revision: str
    output: Path
    suite: str = "tblite"
    task_names: list[str] | None = None
    tasks_file: Path | None = None
    """A JSON manifest naming exactly which task directories to evaluate.

    Required by, and only meaningful for, ``suite = "manifest"``. The point of
    naming the tasks in a committed file rather than deriving them from a rule
    is that a rule over task metadata rots and cannot be audited: you cannot
    read it and know what it picked. A manifest can be read, diffed, and
    reproduced by whatever script generated it.
    """

    adapter: Path | None = None
    """A LoRA adapter directory to serve on top of ``model``.

    An RL run trains an adapter, not a model, so the thing to evaluate is the
    pair. Naming the base and the adapter separately keeps the base pinned by
    revision the way every other evaluation pins it, and lets one committed
    base configuration be compared against the adapter that was trained from
    it. vLLM exposes the adapter under its own id, so ``served_name`` is what a
    request names once one is loaded.
    """

    repetitions: int = Field(default=3, ge=1)
    seed: int = Field(default=42, ge=0)
    concurrency: int = Field(default=4, ge=1)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    @model_validator(mode="after")
    def valid_selection(self):
        if self.task_names is not None:
            if self.suite != "tblite" or not self.task_names:
                raise ValueError("task_names requires tblite and a nonempty selection")
            if len(set(self.task_names)) != len(self.task_names):
                raise ValueError("task_names must be unique")
        return self

    @model_validator(mode="after")
    def supported_suite(self):
        if self.suite not in {"tblite", "dev:trivial", "manifest"}:
            raise ValueError("suite must be tblite, dev:trivial or manifest")
        if (self.suite == "manifest") != (self.tasks_file is not None):
            raise ValueError("tasks_file is required by, and only by, suite = 'manifest'")
        return self

    @property
    def served_name(self) -> str:
        """The model id a request carries; an adapter answers under its own."""
        return self.model if self.adapter is None else self.adapter.name

    def adapter_config(self) -> dict:
        """The adapter's PEFT metadata, checked against the base it names.

        Serving an adapter on the wrong base produces logits rather than an
        error, so the mismatch has to be refused here or not at all.
        """
        assert self.adapter is not None
        config = self.adapter / "adapter_config.json"
        if not config.is_file():
            raise ValueError(f"adapter has no adapter_config.json: {self.adapter}")
        loaded = json.loads(config.read_text())
        trained_on = loaded.get("base_model_name_or_path")
        if trained_on != self.model:
            raise ValueError(f"adapter was trained on {trained_on}, not {self.model}")
        return loaded

    @classmethod
    def read(cls, path: Path) -> "EvalSpec":
        spec = cls.model_validate(tomllib.loads(path.read_text()))
        # All paths are relative to the configuration, never the caller's cwd.
        spec.output = (path.resolve().parent / spec.output).resolve()
        if spec.tasks_file is not None:
            spec.tasks_file = (path.resolve().parent / spec.tasks_file).resolve()
        if spec.adapter is not None:
            spec.adapter = (path.resolve().parent / spec.adapter).resolve()
            spec.adapter_config()
        return spec
