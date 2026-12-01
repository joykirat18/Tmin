"""Named collections of Harbor tasks to train and evaluate on.

A Harbor *task suite* is a directory tree: one subdirectory per task, each with
an ``instruction.md``, a ``task.toml``, an ``environment/`` image definition, and
a ``tests/`` verifier. TRL's ``HarborSpec`` consumes such a tree wholesale, or a
slice of it selected by integer index.

Two things make a raw tree awkward to name on a command line. Integer indices
are a poor way to say "the easy half of the ladder", and not every suite exists
as a tree yet -- the TMax corpus ships in its generator's own format and has to
be translated first. A :class:`TaskSuite` therefore pairs a *resolver*, which
produces the tree and does any one-time work to make it exist, with a predicate
over task metadata. Both are hidden behind the suite's name.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Iterable
from functools import cached_property
from importlib import resources
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Task(BaseModel):
    """One task directory, plus the bits of ``task.toml`` we select on."""

    model_config = ConfigDict(frozen=True)

    name: str
    path: Path
    difficulty: str | None = None
    category: str | None = None
    tags: tuple[str, ...] = ()
    #: Which base layer the image needs. "intricate" means a heavy first build.
    base_image: str | None = None

    @property
    def has_oracle(self) -> bool:
        """Whether the task ships a reference solution Harbor's oracle agent can run."""
        return (self.path / "solution").is_dir()


class TaskSuite(BaseModel):
    """A named slice of a Harbor task tree."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str
    description: str
    #: Returns the ``tasks/`` directory. Called with ``False`` it must answer
    #: cheaply -- ``None`` when the tree is not there yet -- so that merely
    #: listing the suites never triggers a download or a corpus translation.
    tree: Callable[[bool], Path | None]
    #: Kept when it returns True. ``None`` keeps every task.
    keep: Callable[[Task], bool] | None = None

    @cached_property
    def tasks(self) -> tuple[Task, ...]:
        """The tasks this suite selects, in the order Harbor indexes them."""
        selected = tuple(t for t in self._all_tasks if self.keep is None or self.keep(t))
        if not selected:
            raise ValueError(f"Task suite {self.name!r} selected no tasks.")
        return selected

    @cached_property
    def indices(self) -> list[int]:
        """Positions of :attr:`tasks` within the full tree, as ``HarborSpec`` numbers them."""
        wanted = {task.name for task in self.tasks}
        return [i for i, task in enumerate(self._all_tasks) if task.name in wanted]

    @property
    def root(self) -> str:
        """The task tree, as a path ``HarborSpec`` resolves to these same tasks."""
        return str(self.tree(True))

    @property
    def prepared(self) -> bool:
        """Whether the tree exists already, answered without building it."""
        return self.tree(False) is not None

    @cached_property
    def _all_tasks(self) -> tuple[Task, ...]:
        """Every task in the tree, sorted the way Harbor and TRL sort them."""
        return tuple(_read_task(p.parent) for p in sorted(self.tree(True).glob("*/task.toml")))


def _read_task(path: Path) -> Task:
    metadata = tomllib.loads((path / "task.toml").read_text()).get("metadata", {})
    return Task(
        name=path.name,
        path=path,
        difficulty=metadata.get("difficulty"),
        category=metadata.get("category"),
        tags=tuple(metadata.get("tags", ())),
        base_image=metadata.get("base_image"),
    )


# ── resolvers: how a suite's tree comes into existence ──────────────────────


def _from_location(location: str) -> Callable[[bool], Path | None]:
    """A tree that already exists, locally or as a Hugging Face dataset repo."""

    def resolve(materialise: bool = True) -> Path | None:
        local = Path(location)
        if (local / "tasks").is_dir():
            return local / "tasks"
        if local.is_dir() and any(local.glob("*/task.toml")):
            return local
        if not materialise:
            return None
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(location, repo_type="dataset", allow_patterns=["tasks/**"])
        return Path(downloaded) / "tasks"

    return resolve


def _from_tmax_corpus(limit: int | None = None) -> Callable[[bool], Path | None]:
    """The published TMax corpus, translated into Harbor tasks on first use.

    The translation is cached under the workspace and resumes if interrupted,
    so the minutes it costs are paid once per machine rather than once per run.
    Each limit gets its own cache: a tree converted for a 256-task sample must
    not be mistaken for the whole corpus by a later run that asked for all of it.
    """

    def resolve(materialise: bool = True) -> Path | None:
        from terminal_agents_rl import tmax_corpus
        from terminal_agents_rl.settings import settings

        root = settings().workspace / "corpora" / "tmax15k"
        destination = root / (f"harbor-{limit}" if limit else "harbor-all")
        tree = destination / "tasks"
        if any(tree.glob("*/task.toml")):
            return tree
        return tmax_corpus.prepare(destination, limit=limit).tree if materialise else None

    return resolve


def _from_tmax_v11() -> Callable[[bool], Path | None]:
    """TMax v1.1's published Harbor tasks, rewritten once so the training taskset loads them."""

    def resolve(materialise: bool = True) -> Path | None:
        from terminal_agents_rl import tmax_v11_corpus
        from terminal_agents_rl.settings import settings

        destination = settings().workspace / "corpora" / "tmax-v1.1" / "loadable"
        if tree := tmax_v11_corpus.prepared_tree(destination):
            return tree
        return tmax_v11_corpus.prepare(destination) if materialise else None

    return resolve


def _from_rst_corpus() -> Callable[[bool], Path | None]:
    """The published Recursive Task Synthesis Harbor environments."""

    def resolve(materialise: bool = True) -> Path | None:
        from terminal_agents_rl import rst_corpus
        from terminal_agents_rl.settings import settings

        destination = settings().workspace / "corpora" / "recursive-task-synthesis"
        if tree := rst_corpus.prepared_tree(destination):
            return tree
        return rst_corpus.prepare(destination).tree if materialise else None

    return resolve


def _from_hub(repo: str) -> Callable[[bool], Path | None]:
    """A Harbor task tree published as a Hugging Face dataset.

    TerminalBench ships this way and needs no translation: the published tree is
    already ``tasks/<name>/{instruction.md, task.toml, environment/, tests/}``,
    which is what Harbor consumes. Unlike the TMax corpus -- whose tasks carry no
    reference solutions -- these ship ``solution/solve.sh``, so `oracle` can
    check the sandbox path against them.
    """

    def resolve(materialise: bool = True) -> Path | None:
        from terminal_agents_rl.settings import settings

        destination = settings().workspace / "corpora" / repo.split("/")[-1]
        tree = destination / "tasks"
        if any(tree.glob("*/task.toml")):
            return tree
        if not materialise:
            return None

        from huggingface_hub import snapshot_download

        snapshot_download(repo, repo_type="dataset", local_dir=destination)
        return tree

    return resolve


def _listed(filename: str) -> frozenset[str]:
    """Task names listed one per line in ``eval_data/<filename>``, ignoring # comments."""
    text = (Path(__file__).parent.parent / "eval_data" / filename).read_text()
    return frozenset(
        line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")
    )


def _difficulty_is(*levels: str) -> Callable[[Task], bool]:
    return lambda task: task.difficulty in levels


def _tier_is(tier: str) -> Callable[[Task], bool]:
    """Tasks the TMax generator put in *tier*.

    Matched by prefix because the generator writes the tier and its gloss into
    one field: "moderate task (several commands across setup, implementation,
    and verification)". This reads a label the corpus declares about itself,
    which is the whole of what it claims.
    """
    return lambda task: (task.difficulty or "").startswith(tier)


def _tier_is_light(tier: str) -> Callable[[Task], bool]:
    """Tasks in *tier* whose image does not build a torch stack first."""
    in_tier = _tier_is(tier)
    return lambda task: in_tier(task) and task.base_image != "intricate"


def _dev_tree() -> str:
    """The task ladder bundled with this package."""
    return str(resources.files(__name__) / "dev")


_DEV_LADDER = (
    ("dev", "Bundled development ladder: 8 tiny tasks, trivial to medium.", None),
    (
        "dev:trivial",
        "The two easiest bundled tasks; a 2B model should near-saturate these.",
        _difficulty_is("trivial"),
    ),
    (
        "dev:easy",
        "Bundled single-command tasks: grep, sum a column, find the largest file.",
        _difficulty_is("easy"),
    ),
    (
        "dev:medium",
        "Bundled multi-step tasks: fix a syntax error, pass a test, join and aggregate.",
        _difficulty_is("medium"),
    ),
    (
        "dev:solvable",
        "Everything below medium -- the fast smoke-test slice.",
        _difficulty_is("trivial", "easy"),
    ),
)

SUITES: dict[str, TaskSuite] = {
    name: TaskSuite(name=name, description=description, tree=_from_location(_dev_tree()), keep=keep)
    for name, description, keep in _DEV_LADDER
}
SUITES["tmax15k"] = TaskSuite(
    name="tmax15k",
    description="The full TMax RL corpus (~14.6k tasks), translated to Harbor on first use.",
    tree=_from_tmax_corpus(),
)
SUITES["tmax15k:sample"] = TaskSuite(
    name="tmax15k:sample",
    description="The first 256 TMax tasks -- enough to shake out the corpus without converting all of it.",
    tree=_from_tmax_corpus(limit=256),
)
SUITES["tmax15k:short"] = TaskSuite(
    name="tmax15k:short",
    description="TMax sample tasks the generator called short -- a few commands, no heavy image.",
    tree=_from_tmax_corpus(limit=256),
    # The generator labelled each task, and the label is the best guess anyone
    # has at whether a small policy can finish it. A run needs tasks the policy
    # solves *sometimes*: on the moderate and complex ones a 4B scores zero on
    # every rollout, which is a group with no advantage and no gradient, and
    # costs a full batch of 64-turn episodes to find out.
    keep=lambda task: (
        (task.difficulty or "").startswith("short task") and task.base_image != "intricate"
    ),
)
# ── the generator's complexity tiers, over the whole corpus ────────────────
#
# Which tier a policy should train on is not a matter of taste: a group whose
# rollouts all score alike carries no advantage and is thrown away at the cost
# of a full batch of 64-turn episodes, and a tier the policy always solves does
# that as surely as one it never solves. e0014 measured where each model size
# sits. Its estimated dead-group rate at group size 32:
#
#   tier         2B    4B    9B
#   short       77%   41%   57%
#   moderate    33%   25%   76%
#   complex     56%   30%   27%
#   intricate   98%   48%   25%
#
# So the informative band moves right by about one tier per model size, no tier
# suits every model, and `short` suits none of them. These are the whole corpus
# rather than its first 256 tasks, because a run that samples a few hundred
# tasks should not be drawing them all from one end of the generator's output.
for _tier, _description in (
    ("moderate", "several commands across setup, implementation and verification"),
    ("complex", "many commands spanning dependency install, code, config, build and test"),
    ("intricate", "multi-stage, 30-60 commands, against a quantitative verifier"),
):
    SUITES[f"tmax15k:{_tier}"] = TaskSuite(
        name=f"tmax15k:{_tier}",
        description=f"TMax tasks the generator called {_tier}: {_description}.",
        tree=_from_tmax_corpus(),
        keep=_tier_is(f"{_tier} task"),
    )
    # The same tier without the heavy base layer, for a run that keeps drawing
    # *new* tasks rather than cycling a fixed list. Every unseen task costs one
    # image build before its first rollout, and an `intricate` base builds a
    # torch stack first; about one task in eight has one. A fixed-list run pays
    # that once, but a streaming pool pays it all night, so it buys throughput
    # at the price of roughly 12% of the tier.
    SUITES[f"tmax15k:{_tier}-light"] = TaskSuite(
        name=f"tmax15k:{_tier}-light",
        description=(
            f"TMax {_tier} tasks whose images are self-contained; no torch stack to build first."
        ),
        tree=_from_tmax_corpus(),
        keep=_tier_is_light(f"{_tier} task"),
    )

SUITES["tmax15k:light"] = TaskSuite(
    name="tmax15k:light",
    description="TMax sample tasks whose images are self-contained; no torch stack to build first.",
    tree=_from_tmax_corpus(limit=256),
    keep=lambda task: task.base_image != "intricate",
)
SUITES["tmax-v1.1"] = TaskSuite(
    name="tmax-v1.1",
    description="TMax v1.1: 13,565 TMax tasks with hardened verifiers and prebuilt images.",
    tree=_from_tmax_v11(),
)
SUITES["rst"] = TaskSuite(
    name="rst",
    description="All 37,484 validated Recursive Task Synthesis Harbor environments.",
    tree=_from_rst_corpus(),
)
for _difficulty in ("easy", "medium", "hard"):
    SUITES[f"rst:{_difficulty}"] = TaskSuite(
        name=f"rst:{_difficulty}",
        description=f"Recursive Task Synthesis environments labelled {_difficulty}.",
        tree=_from_rst_corpus(),
        keep=_difficulty_is(_difficulty),
    )
SUITES["rst:unrated"] = TaskSuite(
    name="rst:unrated",
    description="Recursive Task Synthesis environments without a difficulty label.",
    tree=_from_rst_corpus(),
    keep=lambda task: task.difficulty is None,
)
#: TerminalBench's published task sets. 2.1 is the established one at 89 tasks;
#: 3.0 is newer and heavier, several of its images carrying gigabytes of data.
SUITES["terminalbench"] = TaskSuite(
    name="terminalbench",
    description="TerminalBench 2.1 -- 89 tasks, published in Harbor's own format.",
    tree=_from_hub("harborframework/terminal-bench-2.1"),
)
SUITES["terminalbench:safe"] = TaskSuite(
    name="terminalbench:safe",
    description="TerminalBench 2.1 without the security tasks.",
    tree=_from_hub("harborframework/terminal-bench-2.1"),
    keep=lambda task: task.category != "security",
)
SUITES["terminalbench:safe-lite"] = TaskSuite(
    name="terminalbench:safe-lite",
    description="TerminalBench 2.1 tasks whose reference solutions pass on the local broker.",
    tree=_from_hub("harborframework/terminal-bench-2.1"),
    keep=lambda task: task.name in _listed("terminalbench_safe_lite.txt"),
)
SUITES["terminalbench3"] = TaskSuite(
    name="terminalbench3",
    description="TerminalBench 3.0 -- 74 newer tasks; some images are multi-gigabyte.",
    tree=_from_hub("harborframework/terminal-bench-3.0"),
)


def get(name: str) -> TaskSuite:
    """Look up a suite by name, or treat *name* as a path to a task tree."""
    if suite := SUITES.get(name):
        return suite
    if Path(name).is_dir():
        return TaskSuite(name=name, description="Local task tree.", tree=_from_location(name))
    raise KeyError(f"Unknown task suite {name!r}. Known suites: {', '.join(sorted(SUITES))}.")


def names() -> Iterable[str]:
    return sorted(SUITES)
