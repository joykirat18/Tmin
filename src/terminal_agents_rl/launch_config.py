"""Node settings owned by our launcher, separate from prime-rl configuration."""

import json
import os
import subprocess
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class LauncherSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    training_buffer_gib: float = Field(default=0, ge=0)


def read_node(path: Path) -> tuple[dict, LauncherSettings]:
    raw = tomllib.loads(path.read_text())
    settings = LauncherSettings.model_validate(raw.pop("launcher", {}))
    return raw, settings


def merge(base: dict, overlay: dict) -> dict:
    result = dict(base)
    for key, value in overlay.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def trainer_devices(config: dict, visible: str) -> list[str]:
    cards = [card.strip() for card in visible.split(",")]
    deployment = config["deployment"]
    first = deployment["num_infer_gpus"]
    count = deployment["num_train_gpus"]
    if not all(cards) or len(cards) != first + count or len(cards) != len(set(cards)):
        raise ValueError("Visible GPU list must match deployment and contain distinct devices")
    return cards[first : first + count]


def resolve_uuid(device: str) -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--id", device, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()


def validate_overrides(overrides: list[str]) -> None:
    # Mapping must describe the command actually launched. Topology belongs in
    # the node overlay; a later config file could silently replace it.
    forbidden = ("--deployment", "--trainer.model.cp")
    if any(arg == "@" or arg.startswith(forbidden) for arg in overrides):
        raise ValueError("Set GPU topology in the node overlay, not command-line overrides")


def prepare_node(recipe: Path, node: Path, destination: Path, overrides=()) -> dict:
    validate_overrides(list(overrides))
    clean, settings = read_node(node)
    config = merge(tomllib.loads(recipe.read_text()), clean)
    devices = trainer_devices(config, os.environ["CUDA_VISIBLE_DEVICES"])
    if settings.training_buffer_gib and len(devices) != 1:
        raise ValueError("TRAINING_BUFFER currently supports exactly one trainer GPU")
    destination.write_text(json.dumps(clean, indent=2) + "\n")
    return {
        "training_buffer_gib": settings.training_buffer_gib,
        "trainer_devices": devices,
        "node_config": str(node.resolve()),
        "effective_node_config": str(destination.resolve()),
    }
