"""The TMax v1.1 pool run trains on the pool as built, in its order, with its sampler."""

import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/tmin_4b"
SIF = ROOT / "experiments/zpd_screen_4b/manifests/excluded-sif.json"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tmax_v11_pool_config", HERE / "make_config.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


make_config = load()
POOL = json.loads((HERE / "pool/tmax_v11_4b_pool_combined.json").read_text())
SIF_TASKS = set(json.loads(SIF.read_text())["tasks"])


def source(name: str) -> dict:
    return tomllib.loads((HERE / name).read_text())["orchestrator"]["train"]["source"][0]


def describe_the_pool():
    def it_has_no_repeated_task() -> None:
        ids = [t["task_id"] for t in POOL["tasks"]]
        assert len(ids) == len(set(ids))

    def it_keeps_the_base_pool_as_its_prefix() -> None:
        base = [t for t in POOL["tasks"] if "pool_rotation" in t["source"]]
        assert [t["rank"] for t in base] == list(range(1, len(base) + 1))


def describe_the_run_config():
    def it_trains_on_the_pool_in_rank_order_without_sif_images() -> None:
        expected = make_config.training_tasks(POOL, SIF_TASKS, make_config.replacements())
        assert source("rl.toml")["env"]["taskset"]["tasks"] == expected
        assert not set(expected) & SIF_TASKS
        assert len(expected) == len(POOL["tasks"]) - len(
            {t["task_id"] for t in POOL["tasks"]} & SIF_TASKS
        )

    def it_swaps_a_replaced_task_in_at_the_same_rank() -> None:
        tasks = source("rl.toml")["env"]["taskset"]["tasks"]
        plain = make_config.training_tasks(POOL, SIF_TASKS)
        for old, new in make_config.replacements().items():
            assert old not in tasks
            assert tasks.index(new) == plain.index(old)
            assert new not in {t["task_id"] for t in POOL["tasks"]}

    def it_uses_the_pools_own_sampler() -> None:
        sampler = source("rl.toml")["curriculum"]["sampler"]
        assert sampler == POOL["order"]["sampler"]

    def it_runs_100_steps() -> None:
        assert tomllib.loads((HERE / "rl.toml").read_text())["max_steps"] == 100
