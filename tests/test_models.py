"""Resolving the model a run starts from."""

from terminal_agents_rl import models


def describe_the_model_catalog():
    def it_offers_the_qwen_sizes_the_recipe_targets():
        assert models.aliases() == ["qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b"]

    def it_quantizes_only_the_size_that_cannot_otherwise_fit_one_card():
        quantized = {a for a, m in models.CATALOG.items() if m.tuning is models.Tuning.QLORA}
        assert quantized == {"qwen3.5-27b"}

    def it_gives_bigger_models_a_bigger_share_of_the_gpu_for_rollouts():
        fractions = [m.vllm_memory_fraction for m in models.CATALOG.values()]
        assert fractions == sorted(fractions)


def describe_resolving_a_model_reference():
    def it_expands_an_alias_to_a_hub_repo_id():
        assert models.resolve("qwen3.5-4b").source == "Qwen/Qwen3.5-4B"

    def it_is_case_insensitive_because_shells_are_not_careful():
        assert models.resolve("QWEN3.5-4B") == models.resolve("qwen3.5-4b")

    def it_accepts_a_checkpoint_path_and_keeps_it_verbatim():
        assert models.resolve("workspace/runs/step-40").source == "workspace/runs/step-40"

    def it_infers_a_checkpoints_settings_from_the_size_in_its_name():
        checkpoint = models.resolve("workspace/runs/qwen3.5-27b-dppo/step-40")
        assert checkpoint.tuning is models.Tuning.QLORA

    def it_lets_a_caller_override_the_tuning_without_touching_the_catalog():
        override = models.resolve("qwen3.5-2b", tuning=models.Tuning.FULL)
        assert override.tuning is models.Tuning.FULL
        assert models.CATALOG["qwen3.5-2b"].tuning is models.Tuning.LORA


def describe_resuming_from_a_checkpoint(tmp_path=None):
    def _adapter(tmp_path, base="Qwen/Qwen3.5-9B"):
        import json

        (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
        return str(tmp_path)

    def it_loads_the_base_the_adapter_was_trained_on(tmp_path):
        resumed = models.resolve(_adapter(tmp_path))
        assert resumed.source == "Qwen/Qwen3.5-9B"
        assert resumed.adapter == str(tmp_path)

    def it_knows_the_difference_between_resuming_and_starting_fresh(tmp_path):
        assert models.resolve(_adapter(tmp_path)).resumes
        assert not models.resolve("qwen3.5-2b").resumes

    def it_inherits_the_settings_of_the_base_it_was_trained_on(tmp_path):
        resumed = models.resolve(_adapter(tmp_path, base="Qwen/Qwen3.5-27B"))
        assert resumed.tuning is models.Tuning.QLORA

    def it_names_the_run_after_the_checkpoint_it_came_from_not_just_final(tmp_path):
        label = models.resolve(_adapter(tmp_path)).label
        assert tmp_path.name in label and "Qwen3.5-9B" in label

    def it_treats_a_plain_directory_as_a_model_not_an_adapter(tmp_path):
        assert not models.resolve(str(tmp_path)).resumes
