"""The taskset that gives verifiers an image for a Dockerfile-only Harbor task.

verifiers refuses a task whose environment is a Dockerfile rather than a pullable
tag. Every task we train on is one, so this taskset supplies the missing build.
What it selects, and when it builds, is the difference between a run that starts
and a run that sits silent for minutes first.
"""

import pytest

from terminal_agents_rl import suites, verifiers_taskset
from terminal_agents_rl.task_images import ContextRef

# verifiers lives in prime-rl's environment, not this project's. These skip
# rather than fail where it is absent, exactly as `test_verifiers_runtime.py`
# does, and run in full under prime-rl's selected environment.
pytest.importorskip("verifiers", reason="verifiers is installed in prime-rl's environment")


def _taskset(**config):
    taskset_cls = verifiers_taskset.taskset_class()
    return taskset_cls(taskset_cls.Config(**config))


def describe_selecting_the_tasks_of_a_suite():
    def it_applies_the_suites_predicate_rather_than_walking_its_tree():
        """A suite is a predicate over a tree, not the tree.

        `tmax15k:light` and `tmax15k:short` resolve to one shared tree and
        differ only in what they keep from it. Walking the tree silently
        trained on both slices at once -- and, for `light`, built the heavy
        base image the suite exists to avoid.
        """
        suite = suites.get("dev:easy")
        selected = [d.name for d in _taskset(suite="dev:easy")._task_dirs()]
        assert selected == [task.name for task in suite.tasks]

    def it_selects_fewer_tasks_than_the_tree_holds_when_the_suite_filters():
        whole_tree = _taskset(suite="dev")._task_dirs()
        one_rung = _taskset(suite="dev:easy")._task_dirs()
        assert 0 < len(one_rung) < len(whole_tree)

    def it_still_narrows_to_an_explicitly_named_subset():
        """`tasks` names individual tasks and composes with the suite's own filter."""
        wanted = suites.get("dev:easy").tasks[0].name
        selected = [d.name for d in _taskset(suite="dev:easy", tasks=[wanted])._task_dirs()]
        assert selected == [wanted]

    def it_refuses_a_named_task_the_suite_does_not_hold():
        """A screened list that lost tasks on load would still start a run."""
        present = suites.get("dev:easy").tasks[0].name
        with pytest.raises(ValueError, match="1 named tasks are not in suite 'dev:easy'"):
            _taskset(suite="dev:easy", tasks=[present, "no-such-task"])._task_dirs()

    def it_keeps_the_order_the_tasks_were_named_in():
        names = [task.name for task in suites.get("dev").tasks[:4]]
        reordered = [names[2], names[0], names[3], names[1]]
        loaded = [task.data.name for task in _taskset(suite="dev", tasks=reordered).load()]
        assert loaded == reordered


def describe_loading_a_taskset():
    def it_replays_a_seeded_random_task_order_without_losing_tasks():
        ordered = [task.data.name for task in _taskset(suite="dev").load()]
        shuffled = [task.data.name for task in _taskset(suite="dev", shuffle_seed=42).load()]
        replayed = [task.data.name for task in _taskset(suite="dev", shuffle_seed=42).load()]
        assert shuffled == replayed
        assert shuffled != ordered
        assert sorted(shuffled) == sorted(ordered)

    def it_limits_the_shuffled_selection_and_preserves_explicit_task_filtering():
        wanted = [task.name for task in suites.get("dev").tasks[:4]]
        selected = _taskset(suite="dev", tasks=wanted, shuffle_seed=42)
        all_names = [task.data.name for task in selected.load()]
        limited = _taskset(suite="dev", tasks=wanted, shuffle_seed=42, limit=2)
        assert [task.data.name for task in limited.load()] == all_names[:2]
        assert set(all_names) == set(wanted)

    def it_contacts_the_broker_for_nothing(monkeypatch):
        """The regression this taskset exists to avoid.

        Loading used to build every task's image first, so a run spent minutes
        before its first rollout and looked, accurately enough, like a hang.
        Refusing the broker outright is the assertion that survives someone
        reintroducing a build under a different name.
        """

        def refuse():
            raise AssertionError("loading a taskset must not reach the broker")

        monkeypatch.setattr("terminal_agents_rl.broker.sandbox_client", refuse)
        assert list(_taskset(suite="dev").load())

    def it_gives_each_dockerfile_task_a_reference_its_runtime_can_build(monkeypatch):
        monkeypatch.setattr(
            "terminal_agents_rl.broker.sandbox_client",
            lambda: pytest.fail("loading a taskset must not reach the broker"),
        )
        tasks = list(_taskset(suite="dev").load())
        refs = [ContextRef.parse(task.data.image) for task in tasks]
        assert all(ref is not None for ref in refs)
        assert [ref.directory.parent.name for ref in refs] == [task.data.name for task in tasks]


def describe_selecting_the_tasks_of_a_bare_tree():
    def it_takes_every_task_under_the_directory():
        tree = suites.get("dev").root
        from_tree = [d.name for d in _taskset(tasks_dir=tree)._task_dirs()]
        assert from_tree == [task.name for task in suites.get("dev").tasks]
