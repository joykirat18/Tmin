"""Translating a TMax task's Apptainer definition into a Harbor task."""

import json

import pytest

from terminal_agents_rl import tmax_corpus

LEGACY_DEF = """\
Bootstrap: docker
From: ubuntu:22.04

%files
    /generator/host/fixtures/report.csv /app/report.csv

%post
    export DEBIAN_FRONTEND=noninteractive
    apt-get update && apt-get install -y jq
"""


@pytest.fixture
def corpus_task(tmp_path):
    """A minimal raw TMax task directory, as the published archive ships them."""
    source = tmp_path / "task_000001_abcdef01"
    (source / "fixtures").mkdir(parents=True)
    (source / "fixtures" / "report.csv").write_text("a,b\n1,2\n")
    (source / "container.def").write_text(LEGACY_DEF)
    (source / "test_final_state.py").write_text("def test_it():\n    assert True\n")
    (source / "task.json").write_text(
        json.dumps(
            {
                "name": "count-rows",
                "description": "Count the rows in /app/report.csv.",
                "domain": "data_querying",
                "task_complexity": "moderate",
                "primitive_skills": ["aggregation"],
            }
        )
    )
    return source


def _rewrite(source, meta_overrides):
    meta = json.loads((source / "task.json").read_text()) | meta_overrides
    (source / "task.json").write_text(json.dumps(meta))


def _convert(source, tmp_path, meta_overrides=None):
    if meta_overrides:
        _rewrite(source, meta_overrides)
    out = tmp_path / "out" / source.name
    assert tmax_corpus._write_task(source, out, tmax_corpus._IntricateBase.vendored())
    return out


def describe_converting_a_legacy_task():
    def it_becomes_a_directory_harbor_recognises(corpus_task, tmp_path):
        out = _convert(corpus_task, tmp_path)
        assert (out / "instruction.md").exists()
        assert (out / "task.toml").exists()
        assert (out / "environment" / "Dockerfile").exists()
        assert (out / "tests" / "test.sh").exists()

    def it_carries_the_instruction_across_verbatim(corpus_task, tmp_path):
        out = _convert(corpus_task, tmp_path)
        assert out.joinpath("instruction.md").read_text() == "Count the rows in /app/report.csv."

    def it_builds_from_the_image_the_definition_named(corpus_task, tmp_path):
        dockerfile = _convert(corpus_task, tmp_path).joinpath("environment/Dockerfile").read_text()
        assert dockerfile.startswith("FROM ubuntu:22.04")

    def it_does_not_add_the_heavy_base_layer_a_legacy_task_never_had(corpus_task, tmp_path):
        out = _convert(corpus_task, tmp_path)
        assert not (out / "environment" / "base_install.sh").exists()

    def it_runs_the_original_post_section_as_a_build_step(corpus_task, tmp_path):
        out = _convert(corpus_task, tmp_path)
        assert "apt-get install -y jq" in (out / "environment" / "post_install.sh").read_text()

    def it_moves_the_noninteractive_flag_into_an_env_directive(corpus_task, tmp_path):
        out = _convert(corpus_task, tmp_path)
        assert (
            "ENV DEBIAN_FRONTEND=noninteractive" in (out / "environment" / "Dockerfile").read_text()
        )
        assert "export DEBIAN_FRONTEND" not in (out / "environment" / "post_install.sh").read_text()

    def it_reports_the_reward_where_harbor_looks_for_it(corpus_task, tmp_path):
        assert (
            "/logs/verifier/reward.txt"
            in _convert(corpus_task, tmp_path).joinpath("tests/test.sh").read_text()
        )


def describe_hardening_apt_in_the_generated_image():
    def it_configures_retries_before_anything_installs(corpus_task, tmp_path):
        """A build's apt work happens under a burst of dozens of sibling builds.

        apt's default is to give up on the first refused connection, so the
        configuration has to be in place before the task's own `%post` runs --
        and before the heavy base layer, for a task that has one.
        """
        dockerfile = _convert(corpus_task, tmp_path).joinpath("environment/Dockerfile").read_text()
        assert tmax_corpus.APT_CONF_PATH in dockerfile
        assert dockerfile.index(tmax_corpus.APT_CONF_PATH) < dockerfile.index("post_install.sh")

    def it_writes_that_layer_identically_for_every_task(corpus_task, tmp_path):
        """Which is what makes it one cached layer instead of 14,601 of them."""
        legacy = _convert(corpus_task, tmp_path).joinpath("environment/Dockerfile").read_text()
        intricate = (
            _convert(corpus_task, tmp_path / "b", {"base_image": "intricate"})
            .joinpath("environment/Dockerfile")
            .read_text()
        )
        prefix = f"RUN echo '{tmax_corpus.APT_RESILIENCE}' > {tmax_corpus.APT_CONF_PATH}"
        assert legacy.splitlines()[:4] == intricate.splitlines()[:4]
        assert prefix in legacy


def describe_staging_fixtures():
    def it_resolves_them_from_the_task_rather_than_the_machine_that_generated_it(
        corpus_task, tmp_path
    ):
        # The definition names an absolute path that exists only on Ai2's machines.
        out = _convert(corpus_task, tmp_path)
        assert (
            out / "environment" / "_fixtures" / "app" / "report.csv"
        ).read_text() == "a,b\n1,2\n"

    def it_copies_them_in_before_the_post_step_that_reads_them(corpus_task, tmp_path):
        dockerfile = _convert(corpus_task, tmp_path).joinpath("environment/Dockerfile").read_text()
        assert dockerfile.index("COPY _fixtures/app/report.csv") < dockerfile.index(
            "post_install.sh"
        )


def describe_converting_an_intricate_task():
    def it_reconstructs_the_shared_base_layer_its_verifier_depends_on(corpus_task, tmp_path):
        out = _convert(corpus_task, tmp_path, {"base_image": "intricate"})
        assert (out / "environment" / "base_install.sh").read_text().strip()

    def it_installs_that_layer_before_the_tasks_own_setup(corpus_task, tmp_path):
        dockerfile = (
            _convert(corpus_task, tmp_path, {"base_image": "intricate"})
            .joinpath("environment/Dockerfile")
            .read_text()
        )
        assert dockerfile.index("base_install.sh") < dockerfile.index("post_install.sh")


def describe_refusing_a_task():
    def it_skips_one_with_no_instruction_to_give_the_policy(corpus_task, tmp_path):
        meta = json.loads((corpus_task / "task.json").read_text()) | {"description": "  "}
        (corpus_task / "task.json").write_text(json.dumps(meta))
        base = tmax_corpus._IntricateBase.vendored()
        assert not tmax_corpus._write_task(corpus_task, tmp_path / "out", base)

    def it_skips_one_with_no_verifier_because_it_can_award_no_reward(corpus_task, tmp_path):
        (corpus_task / "test_final_state.py").unlink()
        base = tmax_corpus._IntricateBase.vendored()
        assert not tmax_corpus._write_task(corpus_task, tmp_path / "out", base)


def describe_reconverting():
    def it_leaves_an_already_converted_task_alone_so_an_interrupted_run_resumes(
        corpus_task, tmp_path
    ):
        out = _convert(corpus_task, tmp_path)
        (out / "instruction.md").write_text("edited by hand")
        _convert(corpus_task, tmp_path)
        assert out.joinpath("instruction.md").read_text() == "edited by hand"
