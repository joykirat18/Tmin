"""The pool-size scaling subsets change only the number of environments."""

import importlib.util
import sys
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/one_pass_and_pool_size"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pool_size_scaling", HERE / "make_subsets.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


subsets = load()
POOL = subsets.pool()
SCREENED, RESERVE = subsets.tiers(POOL)


def taskset(config: dict) -> dict:
    return config["orchestrator"]["train"]["source"][0]


def describe_the_source_pool():
    def it_is_the_unhardened_pools_611_distinct_tasks() -> None:
        assert len(POOL) == 611
        assert len(set(POOL)) == 611

    def it_splits_into_432_screened_and_179_reserve_tasks() -> None:
        assert (len(SCREENED), len(RESERVE)) == (432, 179)
        assert set(SCREENED) == set(POOL[:432])


def describe_subsets():
    def it_has_exactly_n_distinct_tasks_for_every_size() -> None:
        for n in subsets.SIZES:
            chosen = subsets.subset(SCREENED, RESERVE, n)
            assert len(chosen) == n == len(set(chosen))

    def it_nests_every_smaller_subset_inside_every_larger_one() -> None:
        sets = [set(subsets.subset(SCREENED, RESERVE, n)) for n in subsets.SIZES]
        for smaller, larger in zip(sets, sets[1:], strict=False):
            assert smaller < larger

    def it_keeps_the_611s_share_of_4b_screened_tasks() -> None:
        screened = set(SCREENED)
        for n in subsets.SIZES:
            chosen = subsets.subset(SCREENED, RESERVE, n)
            share = sum(task in screened for task in chosen) / n
            assert abs(share - 432 / 611) <= 0.5 / n + 1e-9

    def it_uses_the_whole_pool_at_611() -> None:
        assert set(subsets.subset(SCREENED, RESERVE, 611)) == set(POOL)

    def it_is_the_same_on_every_call() -> None:
        assert subsets.subset(*subsets.tiers(POOL), 50) == subsets.subset(SCREENED, RESERVE, 50)


def describe_rendered_configs():
    def it_differs_across_sizes_only_in_tasks_and_wandb_names() -> None:
        template = (HERE / "rl.template.toml").read_text()
        configs = {
            n: tomllib.loads(subsets.render(subsets.subset(SCREENED, RESERVE, n), template))
            for n in (10, 611)
        }
        for config in configs.values():
            taskset(config)["env"]["taskset"]["tasks"] = None
            config["monitors"]["wandb"]["group"] = None
            config["monitors"]["wandb"]["tags"] = None
        assert configs[10] == configs[611]

    def it_trains_for_100_steps_on_the_verifier_alone() -> None:
        template = (HERE / "rl.template.toml").read_text()
        config = tomllib.loads(subsets.render(subsets.subset(SCREENED, RESERVE, 10), template))
        assert config["max_steps"] == 100
        assert "judges" not in taskset(config)["env"]["taskset"].get("task", {})
        assert config["ckpt"] == {"interval": 10, "keep_last": 3}

    def it_keeps_the_unhardened_judge_pool_settings() -> None:
        template = (HERE / "rl.template.toml").read_text()
        config = tomllib.loads(subsets.render(subsets.subset(SCREENED, RESERVE, 10), template))
        sampler = taskset(config)["curriculum"]["sampler"]
        assert sampler["active"] == 64
        assert sampler["graduate_above"] == 0.85
        assert sampler["max_trials"] == 96
        assert sampler["shuffle"] is False


def describe_the_zpd_redraw_of_n10():
    def it_draws_10_distinct_zpd_candidates_that_are_all_in_the_611() -> None:
        tasks = subsets.redraw_n10()
        assert len(tasks) == len(set(tasks)) == 10
        assert set(tasks) <= set(subsets.REDRAW_N10_ZPD_CANDIDATES) <= set(POOL)

    def it_is_the_same_on_every_call() -> None:
        assert subsets.redraw_n10() == subsets.redraw_n10()

    def it_matches_the_committed_manifest() -> None:
        import json

        manifest = json.loads((HERE / "manifests/n10s2.json").read_text())
        assert manifest["tasks"] == subsets.redraw_n10()
        assert all(0.2 <= m["pass_rate"] <= 0.8 for m in manifest["measured"].values())
        assert all(m["median_rollout_s"] < 900 for m in manifest["measured"].values())

    def it_differs_from_the_nested_configs_only_in_tasks_and_wandb_names() -> None:
        template = (HERE / "rl.template.toml").read_text()
        nested = tomllib.loads(subsets.render(subsets.subset(SCREENED, RESERVE, 10), template))
        zpd = tomllib.loads(subsets.render(subsets.redraw_n10(), template, "10s2"))
        assert zpd["monitors"]["wandb"]["group"].endswith("-n10s2")
        for config in (nested, zpd):
            taskset(config)["env"]["taskset"]["tasks"] = None
            config["monitors"]["wandb"]["group"] = None
            config["monitors"]["wandb"]["tags"] = None
        assert nested == zpd


def describe_the_tmax_v11_n200():
    V11 = subsets.v11_pool()

    def it_reads_the_790_distinct_tasks_of_the_v11_pool() -> None:
        assert len(V11) == len(set(V11)) == 790

    def it_draws_200_distinct_tasks_from_that_pool_the_same_way_every_time() -> None:
        tasks = subsets.v11_subset(V11, 200)
        assert len(tasks) == len(set(tasks)) == 200
        assert set(tasks) <= set(V11)
        assert tasks == subsets.v11_subset(V11, 200)

    def it_matches_the_committed_manifests_and_configs() -> None:
        import json

        for n, tasks in subsets.v11_nested(V11).items():
            manifest = json.loads((HERE / f"manifests/n{n}v11.json").read_text())
            assert manifest["tasks"] == tasks
            config = tomllib.loads((HERE / f"configs/rl-n{n}v11.toml").read_text())
            assert taskset(config)["env"]["taskset"]["tasks"] == tasks

    def it_nests_50_in_100_in_200_in_the_790() -> None:
        nested = subsets.v11_nested(V11)
        assert nested[200] == subsets.v11_subset(V11, 200)
        assert set(nested[50]) < set(nested[100]) < set(nested[200]) < set(V11)
        assert all(len(set(t)) == n for n, t in nested.items())

    def it_differs_from_the_tmax15k_configs_only_in_tasks_source_and_wandb_names() -> None:
        template = (HERE / "rl.template.toml").read_text()
        tmax15k = tomllib.loads(subsets.render(subsets.subset(SCREENED, RESERVE, 200), template))
        v11 = tomllib.loads(subsets.render_v11(subsets.v11_subset(V11, 200), template))
        source = taskset(v11)
        assert source["name"] == "tmax-v11"
        assert source["env"]["taskset"].pop("tasks_dir") == str(subsets.V11_TASKS_DIR)
        assert taskset(tmax15k)["env"]["taskset"].pop("suite") == "tmax15k"
        assert v11["monitors"]["wandb"]["group"].endswith("-n200v11")
        for config in (tmax15k, v11):
            taskset(config)["name"] = None
            taskset(config)["env"]["taskset"]["tasks"] = None
            config["monitors"]["wandb"]["group"] = None
            config["monitors"]["wandb"]["tags"] = None
        assert tmax15k == v11

    def it_extends_200_to_400_inside_the_swapped_pool_without_the_disk_filler() -> None:
        import json

        base = subsets.v11_nested(V11)[200]
        r1 = subsets.v11_pool(subsets.V11_POOL_R1)
        tasks = subsets.apply_swaps(subsets.v11_extend(base, r1, 400), subsets.V11_SWAPS_R2)
        r2 = set(subsets.apply_swaps(r1, subsets.V11_SWAPS_R2))
        assert len(tasks) == len(set(tasks)) == 400
        assert set(base) < set(tasks) <= r2
        assert not {"task_000247_8bbba731", *subsets.V11_SWAPS_R2} & set(tasks)
        assert json.loads((HERE / "manifests/n400v11.json").read_text())["tasks"] == tasks
        config = tomllib.loads((HERE / "configs/rl-n400v11.toml").read_text())
        assert taskset(config)["env"]["taskset"]["tasks"] == tasks


def describe_the_random_tmax_v11_n100():
    VALIDATED = subsets.v11_pool(subsets.V11_VALIDATED)

    def it_reads_the_6860_validated_tasks_docker_can_load() -> None:
        assert len(VALIDATED) == len(set(VALIDATED)) == 6860

    def it_draws_100_distinct_validated_tasks_the_same_way_every_time() -> None:
        tasks = subsets.v11_random(100)
        assert len(tasks) == len(set(tasks)) == 100
        assert set(tasks) <= set(VALIDATED)
        assert tasks == subsets.v11_random(100)

    def it_leaves_out_every_known_disk_filler() -> None:
        assert not set(subsets.v11_random(100)) & set(subsets.V11_DISK_FILLERS)

    def it_matches_the_committed_manifest_and_config() -> None:
        import json

        tasks = subsets.v11_random(100)
        manifest = json.loads((HERE / "manifests/n100v11rand.json").read_text())
        assert manifest["tasks"] == tasks
        config = tomllib.loads((HERE / "configs/rl-n100v11rand.toml").read_text())
        assert taskset(config)["env"]["taskset"]["tasks"] == tasks

    def it_differs_from_n100v11_only_in_tasks_and_wandb_names() -> None:
        rand = tomllib.loads((HERE / "configs/rl-n100v11rand.toml").read_text())
        zpd = tomllib.loads((HERE / "configs/rl-n100v11.toml").read_text())
        assert rand["monitors"]["wandb"]["group"].endswith("-n100v11rand")
        for config in (rand, zpd):
            taskset(config)["env"]["taskset"]["tasks"] = None
            config["monitors"]["wandb"]["group"] = None
            config["monitors"]["wandb"]["tags"] = None
        assert rand == zpd


def describe_the_one_pass_over_tmax_v11():
    VALIDATED = subsets.v11_pool(subsets.V11_VALIDATED)
    CONFIG = tomllib.loads((HERE / "configs/rl-n6837v11onepass.toml").read_text())

    def it_takes_every_validated_task_except_the_disk_fillers_once() -> None:
        tasks = subsets.v11_onepass()
        assert len(tasks) == len(set(tasks)) == 6837
        assert set(tasks) == set(VALIDATED) - set(subsets.V11_DISK_FILLERS)

    def it_shuffles_them_the_same_way_every_time() -> None:
        assert subsets.v11_onepass() == subsets.v11_onepass()
        assert subsets.v11_onepass() != sorted(subsets.v11_onepass())

    def it_matches_the_committed_manifest_and_config() -> None:
        import json

        tasks = subsets.v11_onepass()
        manifest = json.loads((HERE / "manifests/n6837v11onepass.json").read_text())
        assert manifest["tasks"] == tasks
        assert taskset(CONFIG)["env"]["taskset"]["tasks"] == tasks

    def it_uses_the_standard_sampler_with_nothing_adaptive() -> None:
        assert "curriculum" not in taskset(CONFIG)

    def it_differs_from_n100v11rand_only_in_tasks_sampler_and_wandb_names() -> None:
        rand = tomllib.loads((HERE / "configs/rl-n100v11rand.toml").read_text())
        onepass = tomllib.loads((HERE / "configs/rl-n6837v11onepass.toml").read_text())
        del taskset(rand)["curriculum"]
        for config in (rand, onepass):
            taskset(config)["env"]["taskset"]["tasks"] = None
            config["monitors"]["wandb"]["group"] = None
            config["monitors"]["wandb"]["tags"] = None
        assert rand == onepass

    def it_differs_from_its_ll_copy_only_in_wandb_names() -> None:
        ll = tomllib.loads((HERE / "configs/rl-n6837v11onepassll.toml").read_text())
        nas = tomllib.loads((HERE / "configs/rl-n6837v11onepass.toml").read_text())
        assert taskset(ll)["env"]["taskset"]["tasks_dir"] == str(subsets.LL_TASKS_DIR)
        assert ll["monitors"]["wandb"]["group"].endswith("-n6837v11onepassll")
        for config in (ll, nas):
            taskset(config)["env"]["taskset"]["tasks_dir"] = None
            config["monitors"]["wandb"]["group"] = None
            config["monitors"]["wandb"]["tags"] = None
        assert ll == nas
