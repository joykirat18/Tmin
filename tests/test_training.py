"""Building a training run from the strings a command line supplies."""

import pytest

from terminal_agents_rl import training
from terminal_agents_rl.models import Tuning


def describe_building_a_run_specification():
    def it_resolves_a_model_alias_and_a_suite_name_together():
        spec = training.build(model="qwen3.5-4b", suite="dev:easy")
        assert spec.policy.source == "Qwen/Qwen3.5-4B"
        assert {task.difficulty for task in spec.suite.tasks} == {"easy"}

    def it_defaults_to_grpo_because_dppo_is_the_deliberate_choice():
        assert training.build().algorithm is training.Algorithm.GRPO

    def it_accepts_the_algorithm_as_a_plain_string_from_a_shell():
        assert training.build(algorithm="dppo").algorithm is training.Algorithm.DPPO

    def it_lets_a_caller_force_full_finetuning_over_the_catalog_default():
        assert training.build(model="qwen3.5-2b", tuning="full").policy.tuning is Tuning.FULL


def describe_the_cost_of_a_step():
    def it_multiplies_group_size_by_the_number_of_tasks():
        spec = training.build(group_size=8, tasks_per_step=4)
        assert spec.rollouts_per_step == 32

    def it_is_what_the_summary_reports_because_it_is_the_number_that_bounds_wall_clock():
        spec = training.build(group_size=8, tasks_per_step=4)
        assert "32 (4 tasks x 8)" == spec.summary()["rollouts/step"]


def describe_the_accumulation_window():
    def it_matches_the_generation_window_so_a_whole_group_lands_in_one_update():
        spec = training.build(group_size=8, tasks_per_step=4, micro_batch_size=1)
        assert spec.accumulation_steps() == spec.rollouts_per_step

    def it_shrinks_when_a_device_can_hold_more_rollouts_per_forward_pass():
        spec = training.build(group_size=8, tasks_per_step=4, micro_batch_size=4)
        assert spec.accumulation_steps() == 8

    def it_divides_the_work_across_processes():
        spec = training.build(group_size=8, tasks_per_step=4, micro_batch_size=1)
        assert spec.accumulation_steps(world_size=4) == 8

    def it_refuses_a_split_that_would_drop_or_duplicate_rollouts():
        spec = training.build(group_size=8, tasks_per_step=4, micro_batch_size=5)
        with pytest.raises(ValueError, match="do not divide evenly"):
            spec.accumulation_steps()


def describe_claiming_a_rendezvous_port():
    def it_picks_a_free_port_so_two_runs_can_share_a_machine(monkeypatch):
        monkeypatch.delenv("MASTER_PORT", raising=False)
        assert int(training.claim_distributed_port()) > 0

    def it_respects_a_port_a_real_launcher_already_chose(monkeypatch):
        monkeypatch.setenv("MASTER_PORT", "29777")
        assert training.claim_distributed_port() == "29777"


def describe_naming_a_run():
    def it_derives_a_directory_from_the_model_algorithm_and_suite():
        spec = training.build(model="qwen3.5-2b", suite="dev:easy", algorithm="dppo")
        assert spec.run_name == "Qwen3.5-2B-dppo-dev-easy"

    def it_keeps_the_name_filesystem_safe_even_though_suite_names_contain_colons():
        assert ":" not in training.build(suite="dev:medium").run_name

    def it_prefers_an_explicit_name():
        assert training.build(name="ablation-7").run_name == "ablation-7"

    def it_puts_every_run_under_the_workspace():
        assert "workspace/runs" in str(training.build().output_dir)


def describe_a_run_specification():
    def it_is_frozen_so_a_running_job_cannot_drift_from_what_was_logged():
        spec = training.build()
        with pytest.raises(Exception):
            spec.steps = 5


def describe_the_summary_printed_before_a_run():
    def it_says_plainly_when_a_run_starts_from_scratch():
        assert "no (new adapter)" == training.build().summary()["resuming"]

    def it_names_the_adapter_a_resumed_run_continues(tmp_path):
        import json

        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-2B"})
        )
        assert training.build(model=str(tmp_path)).summary()["resuming"] == str(tmp_path)


def describe_the_system_turn_every_prompt_carries():
    """The harness's contract with the model, prepended to each task row.

    `_dataset` is the only place it is attached, and nothing else in the run
    touches it -- so when the vanillux surface moved modules, this call site
    broke while every test still passed, and the failure surfaced only after a
    4B model had finished loading. Driving the function is what catches that.
    """

    def it_prepends_the_harness_system_prompt_to_every_row():
        from terminal_agents_rl import training, vanillux

        rows = [{"prompt": [{"role": "user", "content": ""}]}]
        prepared = training._dataset(_HarborStub(rows))
        assert prepared[0]["prompt"][0] == {
            "role": "system",
            "content": vanillux.SYSTEM_PROMPT,
        }

    def it_keeps_the_turns_harbor_already_emitted():
        from terminal_agents_rl import training

        rows = [{"prompt": [{"role": "user", "content": ""}]}]
        prepared = training._dataset(_HarborStub(rows))
        assert prepared[0]["prompt"][1]["role"] == "user"


class _HarborStub:
    """Just enough of `HarborSpec` for `_dataset`: a mappable train_dataset."""

    def __init__(self, rows):
        self.train_dataset = _RowsStub(rows)


class _RowsStub(list):
    def map(self, function):
        return _RowsStub({**row, **function(row)} for row in self)
