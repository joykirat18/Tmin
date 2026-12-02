"""Task subsets and training configs for the pool-size ablation and the Single-Visit baseline.

The first (earlier, TMax v1.0) version of the ablation draws nested subsets of the 611-task
v1.0 ZPD pool built for TMin-4B-Unhardened-Verifier.

The 611 tasks come from ``unhardened_verifier_stage1/rl.toml``,
ranked by that experiment's ``select_tasks.py``: positions 0-431 are tasks the
4B screen passed 1/8 to 12/16 of the time, positions 432-610 the reserve that
only the 9B screen saw. Each tier is shuffled once with a fixed seed, and a
subset of size N takes the first ``round(N * 432/611)`` tasks of the 4B tier and
the rest from the 9B tier. Every subset therefore holds the 611's mix of the two
tiers, and each subset contains every smaller one, so the only thing that changes
along the curve is the number of environments.

    python experiments/one_pass_and_pool_size/make_subsets.py

writes ``manifests/n{N}.json`` and ``configs/rl-n{N}.toml`` for every size.
"""

from __future__ import annotations

import json
import random
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "experiments/unhardened_verifier_stage1/rl.toml"
TEMPLATE = HERE / "rl.template.toml"

SIZES = (10, 25, 50, 100, 200, 400, 611)
SCREENED_4B = 432
SEED = 20261101


def pool(source: Path = SOURCE) -> list[str]:
    """The 611 task ids in select_tasks.py's ranked order."""
    config = tomllib.loads(source.read_text())
    tasks = config["orchestrator"]["train"]["source"][0]["env"]["taskset"]["tasks"]
    if len(tasks) != len(set(tasks)):
        raise ValueError("the source pool repeats a task")
    return list(tasks)


def tiers(tasks: list[str], seed: int = SEED) -> tuple[list[str], list[str]]:
    """The 4B-screened and 9B-reserve tiers, each shuffled once."""
    rng = random.Random(seed)
    screened, reserve = tasks[:SCREENED_4B], tasks[SCREENED_4B:]
    rng.shuffle(screened)
    rng.shuffle(reserve)
    return screened, reserve


def subset(screened: list[str], reserve: list[str], n: int, seed: int = SEED) -> list[str]:
    """The first n tasks across both tiers, in a seeded training order."""
    total = len(screened) + len(reserve)
    if not 0 < n <= total:
        raise ValueError(f"n must be in 1..{total}, got {n}")
    from_screened = min(len(screened), round(n * len(screened) / total))
    chosen = screened[:from_screened] + reserve[: n - from_screened]
    random.Random(f"{seed}-order-{n}").shuffle(chosen)
    return chosen


def render(tasks: list[str], template: str, label: str | None = None) -> str:
    """The training config for one subset; ``label`` names it in wandb (default: N)."""
    listing = "[\n" + "".join(f'    "{task}",\n' for task in tasks) + "]"
    text = template.format(n=len(tasks), tasks=listing)
    if label:
        text = text.replace(f'-n{len(tasks)}"', f'-n{label}"').replace(
            f'"n{len(tasks)}"]', f'"n{label}"]'
        )
    return text


# N=10 redraw. The nested N=10 drew 4 tasks the 4B almost never solves; they ran to the
# 1140 s budget and took half its rollout time. This N=10 is drawn from the zone of proximal
# development instead: tasks of the 611 measured on the fast A6000 runs (N=25 and N=50, >= 32 rollouts)
# with pass rate in [0.2, 0.8] and median rollout under 900 s. It is a seeded random 10 of those 25,
# not a random subset of the 611 and not nested in the larger subsets; report it as such.
REDRAW_N10_ZPD_CANDIDATES = (
    "task_000012_58fdcccc",
    "task_000047_afbf5dcc",
    "task_000063_e9329728",
    "task_000235_c8d81611",
    "task_000315_295b6f71",
    "task_000460_c8fd232c",
    "task_000496_7cb9fcdb",
    "task_000516_e5605491",
    "task_000518_a1762ff1",
    "task_000594_afb55b0a",
    "task_000657_8a6da3d4",
    "task_000670_3acaaa09",
    "task_000701_d0fe6657",
    "task_000707_1b3b8e20",
    "task_000756_0a07d922",
    "task_000759_0cf8df8e",
    "task_000788_164b1ca2",
    "task_000822_57a25ce8",
    "task_001225_556cc66b",
    "task_001518_a3122a8f",
    "task_001522_c5f0015f",
    "task_001539_4a8bab7c",
    "task_003479_48a0caa1",
    "task_008141_7cd485cd",
    "task_009546_61bbca6c",
)


def redraw_n10(seed: int = SEED) -> list[str]:
    """A seeded random 10 of the ZPD candidates, in a seeded training order."""
    rng = random.Random(f"n10-zpd-{seed}")
    return rng.sample(list(REDRAW_N10_ZPD_CANDIDATES), 10)


def write_redraw(out: Path = HERE, stats: dict | None = None) -> list[str]:
    tasks = redraw_n10()
    existing = out / "manifests/n10s2.json"
    if stats is None and existing.exists():
        # The measured stats came from the N=25/N=50 runs; keep them on a regenerate.
        stats = json.loads(existing.read_text()).get("measured")
    manifest = {
        "n": 10,
        "label": "10s2",
        "seed": SEED,
        "rule": "seeded random 10 of REDRAW_N10_ZPD_CANDIDATES: pass rate in [0.2, 0.8] and median "
        "rollout < 900 s, measured on the N=25/N=50 runs (>= 32 rollouts per task)",
        "candidates": list(REDRAW_N10_ZPD_CANDIDATES),
        "measured": stats or {},
        "source": str(SOURCE.relative_to(ROOT)),
        "tasks": tasks,
    }
    (out / "manifests/n10s2.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "configs/rl-n10s2.toml").write_text(render(tasks, TEMPLATE.read_text(), "10s2"))
    return tasks


# TMax v1.1 (TMax-Hardened) points, the version reported in the paper. N=200 is drawn from the
# 790-task TMax v1.1 ZPD pool trained by tmin_4b (tmin_4b/tasks.txt as first committed, sha256
# b14320a4...; the 6 SIF-image tasks are already excluded). It is a seeded random subset of that
# pool, nested inside the full v1.1 run, not inside the tmax15k points above.
V11_POOL = HERE / "manifests/tmax-v11-pool-790.txt"
# The converted v1.1 task tree (built by experiments/zpd_screen_4b/convert.py). TOML cannot expand
# environment variables and prime-rl runs the orchestrator from third_party/prime-rl, so the configs
# name it relative to that directory, i.e. <repo>/workspace/corpora/...; use an absolute path if
# TARL_WORKSPACE lives elsewhere.
V11_TASKS_DIR = "../../workspace/corpora/tmax-13k-v1.1/tarl-tasks"
# Largest first: N=200 is a seeded random 200 of the 790; each smaller size is a seeded random subset
# of the next larger one, so 10 < 25 < 50 < 100 < 200 < 790 nest.
V11_SIZES = (200, 100, 50, 25, 10)


def v11_pool(path: Path = V11_POOL) -> list[str]:
    tasks = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(tasks) != len(set(tasks)):
        raise ValueError("the v1.1 pool repeats a task")
    return tasks


def v11_subset(tasks: list[str], n: int, seed: int = SEED) -> list[str]:
    """A seeded random n of the v1.1 pool, in a seeded training order."""
    return random.Random(f"v11-{seed}-{n}").sample(tasks, n)


def v11_nested(tasks: list[str], sizes: tuple[int, ...] = V11_SIZES, seed: int = SEED) -> dict:
    """{n: tasks}: the largest size from the pool, each smaller one a seeded subset of the last."""
    ordered = sorted(sizes, reverse=True)
    nested = {ordered[0]: v11_subset(tasks, ordered[0], seed)}
    for parent, n in zip(ordered, ordered[1:]):
        nested[n] = random.Random(f"v11-{seed}-nest-{n}").sample(nested[parent], n)
    return nested


def render_v11(
    tasks: list[str], template: str, tasks_dir: str = V11_TASKS_DIR, label: str | None = None
) -> str:
    """The pool-size config for a v1.1 subset: same recipe, v1.1 tasks read from tasks_dir."""
    text = render(tasks, template, label or f"{len(tasks)}v11")
    for old, new in (
        ('name = "tmax15k"', 'name = "tmax-v11"'),
        ('env.taskset.suite = "tmax15k"', f'env.taskset.tasks_dir = "{tasks_dir}"'),
    ):
        if text.count(old) != 1:
            raise ValueError(f"template no longer has exactly one {old!r}")
        text = text.replace(old, new)
    return text


# N=400: it must contain N=200's 200 tasks unchanged, so it is N=200 plus a seeded 200 drawn from the
# rest of the *current* v1.1 pool. That is the 790-task list after tmin_4b's swap of disk-filler
# task_000247_8bbba731 for task_003140_6d842e09 (tmin_4b/replacements.json), copied to
# manifests/tmax-v11-pool-790-r1.txt.
V11_POOL_R1 = HERE / "manifests/tmax-v11-pool-790-r1.txt"
V11_EXTEND = (400,)
# Second swap (tmin_4b/replacements.json, applied at that run's step-20 resume): two disk-fillers out of the 790, each replaced in place. Applied in place to N=400 too, so
# it stays inside the 790. Neither old task is in N<=200, so 50 < 100 < 200 < 400 still nest.
V11_SWAPS_R2 = {
    "task_000672_0f6d1fb1": "task_009163_6f6436e0",
    "task_000062_f7213dd3": "task_008401_59702603",
}


def v11_extend(base: list[str], pool: list[str], n: int, seed: int = SEED) -> list[str]:
    """base plus a seeded n - len(base) more from the rest of pool, in a seeded training order."""
    rest = [task for task in pool if task not in set(base)]
    tasks = base + random.Random(f"v11-{seed}-extend-{n}").sample(rest, n - len(base))
    random.Random(f"v11-{seed}-order-{n}").shuffle(tasks)
    return tasks


def apply_swaps(tasks: list[str], swaps: dict[str, str]) -> list[str]:
    """Each swapped-out task replaced in place; a replacement must not already be in the list."""
    clash = set(swaps.values()) & set(tasks)
    if clash:
        raise ValueError(f"replacements already present: {sorted(clash)}")
    return [swaps.get(task, task) for task in tasks]


def write_v11_extended(
    out: Path = HERE, sizes: tuple[int, ...] = V11_EXTEND
) -> dict[int, list[str]]:
    base = v11_nested(v11_pool())[max(V11_SIZES)]
    template = TEMPLATE.read_text()
    written = {}
    for n in sizes:
        tasks = apply_swaps(v11_extend(base, v11_pool(V11_POOL_R1), n), V11_SWAPS_R2)
        manifest = {
            "n": n,
            "label": f"{n}v11",
            "seed": SEED,
            "rule": f"the N={max(V11_SIZES)} v1.1 subset plus a seeded {n - len(base)} more from the "
            "rest of manifests/tmax-v11-pool-790-r1.txt (the pool after the task_000247 swap), then "
            "V11_SWAPS_R2 applied in place",
            "swaps": V11_SWAPS_R2,
            "source": "experiments/tmin_4b/tasks.txt (after the first swap)",
            "tasks_dir": str(V11_TASKS_DIR),
            "tasks": tasks,
        }
        (out / f"manifests/n{n}v11.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (out / f"configs/rl-n{n}v11.toml").write_text(render_v11(tasks, template))
        written[n] = tasks
    return written


def write_v11(out: Path = HERE, sizes: tuple[int, ...] = V11_SIZES) -> dict[int, list[str]]:
    template = TEMPLATE.read_text()
    written = {}
    largest = max(sizes)
    for n, tasks in v11_nested(v11_pool(), sizes).items():
        parent = "the 790-task TMax v1.1 pool (manifests/tmax-v11-pool-790.txt)"
        if n != largest:
            parent = f"the N={min(s for s in sizes if s > n)} v1.1 subset"
        manifest = {
            "n": n,
            "label": f"{n}v11",
            "seed": SEED,
            "rule": f"seeded random {n} of {parent}",
            "source": "experiments/tmin_4b/tasks.txt (before any swap)",
            "tasks_dir": str(V11_TASKS_DIR),
            "tasks": tasks,
        }
        (out / f"manifests/n{n}v11.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (out / f"configs/rl-n{n}v11.toml").write_text(render_v11(tasks, template))
        written[n] = tasks
    return written


def write_all(out: Path = HERE, sizes: tuple[int, ...] = SIZES) -> dict[int, list[str]]:
    screened, reserve = tiers(pool())
    screened_set = set(screened)
    template = TEMPLATE.read_text()
    (out / "manifests").mkdir(exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)
    written = {}
    for n in sizes:
        tasks = subset(screened, reserve, n)
        manifest = {
            "n": n,
            "seed": SEED,
            "source": str(SOURCE.relative_to(ROOT)),
            "screened_4b": sum(task in screened_set for task in tasks),
            "tasks": tasks,
        }
        (out / f"manifests/n{n}.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (out / f"configs/rl-n{n}.toml").write_text(render(tasks, template))
        written[n] = tasks
    return written


# The "ll" label suffix: the same pools, order and recipe, run on a cluster without Docker, under
# their own label so run directories and wandb groups stay separate. Sandboxes there come from an
# Apptainer runtime of the sandbox broker on the training node. The task tree is the same one
LL_TASKS_DIR = V11_TASKS_DIR
LL_SIZES = (25, 10, 400)
LL_HEADER = """# N={n}v11, label {n}v11ll: the same pool, order and recipe as configs/rl-n{n}v11.toml.
# Differences, all forced by the hardware it ran on:
#   - sandboxes come from an Apptainer runtime of the sandbox broker on the training node (host
#     network, CPU pinning for the 1-CPU limit, a watchdog for the 2 GB one, images rebuilt
#     root-owned so the fakeroot sandbox can write files the image gave to other users);
#   - 4x RTX PRO 6000 Blackwell 96 GB (node-rtxpro6000-96g.toml), faster than the A6000 nodes. The
#     1140 s agent budget is wall-clock, so this is a hardware deviation.
"""


def render_ll(n: int, config: str) -> str:
    text = config
    group = f'group = "pool-size-scaling-qwen35-4b-n{n}v11"'
    tags = f'"n{n}v11"]'
    for old, new in (
        (group, group[:-1] + 'll"'),
        (tags, f'"n{n}v11", "apptainer", "rtx-pro-6000"]'),
    ):
        if text.count(old) != 1:
            raise ValueError(f"config no longer has exactly one {old!r}")
        text = text.replace(old, new)
    return LL_HEADER.format(n=n) + text


def write_ll(out: Path = HERE, sizes: tuple[int, ...] = LL_SIZES) -> list[int]:
    for n in sizes:
        config = (out / f"configs/rl-n{n}v11.toml").read_text()
        (out / f"configs/rl-n{n}v11ll.toml").write_text(render_ll(n, config))
    return list(sizes)


# Random N=100 from TMax v1.1 (drawn from the validated tasks Docker can load). The control for
# N=100v11: same size and recipe, but the tasks are not pass-rate screened. Drawn from the 6,860
# tasks the ZPD screen started from (zpd_screen_4b shard-a + shard-b:
# validation_status == validated, minus the 155 SIF images Docker can't load), minus every task a
# host's disk guard has removed. The fillers are left out because each runaway writes 40+ GB on the
# shared broker disk; that is the only filter on top of validated-and-loadable.
V11_VALIDATED = HERE / "manifests/tmax-v11-validated-loadable-6860.txt"
V11_DISK_FILLERS = (
    # ZPD screen removals ("runtime container is missing" in collections zpd-a/b, shard-a/b).
    "task_002469_6ef1942e",
    "task_004061_00a8d006",
    "task_004352_ca6d16b8",
    "task_004791_cc6e17d8",
    "task_005553_9ef78498",
    "task_005631_a18c1fc6",
    "task_008191_28d52122",
    "task_008980_88a39fd3",
    # Training-run removals (this README's runaway list, tmin_4b/replacements.json).
    "task_000062_f7213dd3",
    "task_000247_8bbba731",
    "task_000460_c8fd232c",
    "task_000672_0f6d1fb1",
    "task_000924_f91bed0e",
    "task_000982_1532bccd",
    "task_001005_996f92c7",
    "task_001518_a3122a8f",
    "task_001522_c5f0015f",
    "task_001923_f32935cc",
    "task_002152_83b39322",
    "task_002159_7b4ba626",
    "task_002297_bad28e34",
    "task_004433_92165326",
    "task_004463_fcebde78",
    "task_004710_668cf18c",
    "task_009553_d57f7c80",
)
V11_RANDOM_LABEL = "100v11rand"


def v11_random(n: int = 100, seed: int = SEED) -> list[str]:
    """A seeded random n of the validated, loadable v1.1 tasks, minus disk-fillers, in draw order."""
    tasks = v11_pool(V11_VALIDATED)
    eligible = [task for task in tasks if task not in set(V11_DISK_FILLERS)]
    return random.Random(f"v11-random-{seed}-{n}").sample(eligible, n)


def write_v11_random(out: Path = HERE, n: int = 100) -> list[str]:
    tasks = v11_random(n)
    label = V11_RANDOM_LABEL
    manifest = {
        "n": n,
        "label": label,
        "seed": SEED,
        "rule": f"seeded random {n} of manifests/tmax-v11-validated-loadable-6860.txt minus "
        "V11_DISK_FILLERS; no pass-rate screen",
        "source": "zpd_screen_4b/manifests/shard-{a,b}.json",
        "excluded_disk_fillers": list(V11_DISK_FILLERS),
        "in_790_pool": sorted(set(tasks) & set(v11_pool(V11_POOL_R1))),
        "tasks_dir": str(V11_TASKS_DIR),
        "tasks": tasks,
    }
    (out / f"manifests/n{label}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    config = render_v11(tasks, TEMPLATE.read_text(), label=label)
    (out / f"configs/rl-n{label}.toml").write_text(config)
    return tasks


# Single-Visit-4B: one pass over TMax v1.1 with no adaptive sampling, 100 updates. The paper's baseline
# for training on a large corpus (as in TMax): every validated, loadable task
# (minus disk-fillers) in one seeded shuffle, walked in order by prime-rl's standard sampler. No
# pass-rate screen, no pool, no retirement. Unanimous groups are still dropped at admission
# (constant_trainer_batch_size, as in TMax's --active_sampling), so an update draws as many tasks as
# it takes to fill 8 live groups. The standard sampler cycles after the last task; 100 updates would
# have to spend more than 68 tasks per update (6,837 tasks; 23 of the 25 fillers are in the list) to reach it.
V11_ONEPASS_LABEL = "6837v11onepass"
POOL_SAMPLER_START = "# Sample 64 tasks at a time"
POOL_SAMPLER_END = "curriculum.sampler.seed = 20260925\n"
STANDARD_SAMPLER = (
    "# No curriculum sampler: prime-rl's standard sampler walks env.taskset.tasks in the order listed\n"
    "# (one seeded shuffle, make_subsets.py), each task once, with nothing adaptive. Unanimous groups\n"
    "# are dropped at admission by constant_trainer_batch_size above.\n"
)


def v11_onepass(seed: int = SEED) -> list[str]:
    """Every validated, loadable v1.1 task minus disk-fillers, in one seeded order."""
    fillers = set(V11_DISK_FILLERS)
    tasks = [task for task in v11_pool(V11_VALIDATED) if task not in fillers]
    random.Random(f"v11-onepass-{seed}").shuffle(tasks)
    return tasks


def standard_sampler(config: str) -> str:
    """config with the streaming-pool sampler block replaced by prime-rl's standard sampler."""
    start = config.index(POOL_SAMPLER_START)
    end = config.index(POOL_SAMPLER_END, start) + len(POOL_SAMPLER_END)
    config = config[:start] + STANDARD_SAMPLER + config[end:]
    if config.count('"streaming-pool"') != 1:
        raise ValueError('template no longer has exactly one "streaming-pool" wandb tag')
    return config.replace('"streaming-pool"', '"one-pass"')


def write_v11_onepass(out: Path = HERE) -> list[str]:
    tasks = v11_onepass()
    label = V11_ONEPASS_LABEL
    manifest = {
        "n": len(tasks),
        "label": label,
        "seed": SEED,
        "rule": "every task of manifests/tmax-v11-validated-loadable-6860.txt minus V11_DISK_FILLERS, "
        "in one seeded shuffle; standard sampler (one pass, no adaptive sampling)",
        "source": "zpd_screen_4b/manifests/shard-{a,b}.json",
        "excluded_disk_fillers": list(V11_DISK_FILLERS),
        "tasks_dir": str(V11_TASKS_DIR),
        "tasks": tasks,
    }
    (out / f"manifests/n{label}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    config = standard_sampler(render_v11(tasks, TEMPLATE.read_text(), label=label))
    (out / f"configs/rl-n{label}.toml").write_text(config)
    (out / f"configs/rl-n{label}ll.toml").write_text(for_ll(config, label))
    return tasks


# The run reported as Single-Visit-4B used the "ll" variant (label "6837v11onepassll"): same config,
# only the hardware and sandbox runtime differ.
LL_ONEPASS_HEADER = LL_HEADER.replace(
    "N={n}v11, label {n}v11ll: the same pool, order and recipe as configs/rl-n{n}v11.toml.",
    "N={n}, label {n}ll: the same tasks, order and recipe as configs/rl-n{n}.toml.",
)


def for_ll(config: str, label: str) -> str:
    """config for the one-pass "ll" run: its wandb names and the hardware header."""
    text = config
    for old, new in (
        (f'-n{label}"', f'-n{label}ll"'),
        (f'"n{label}"]', f'"n{label}", "apptainer", "rtx-pro-6000"]'),
    ):
        if text.count(old) != 1:
            raise ValueError(f"config no longer has exactly one {old!r}")
        text = text.replace(old, new)
    return LL_ONEPASS_HEADER.format(n=label) + text


if __name__ == "__main__":
    for n, tasks in write_all().items():
        print(f"n={n}: {len(tasks)} tasks -> configs/rl-n{n}.toml")
    print(f"n=10s2: {len(write_redraw())} tasks -> configs/rl-n10s2.toml")
    for n, tasks in {**write_v11(), **write_v11_extended()}.items():
        print(f"n={n}v11: {len(tasks)} tasks -> configs/rl-n{n}v11.toml")
    label = V11_RANDOM_LABEL
    print(f"n={label}: {len(write_v11_random())} tasks -> configs/rl-n{label}.toml")
    label = V11_ONEPASS_LABEL
    print(f"n={label}: {len(write_v11_onepass())} tasks -> configs/rl-n{label}.toml")
    for n in write_ll():
        print(f"n={n}v11ll -> configs/rl-n{n}v11ll.toml")
