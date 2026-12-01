"""The settings that carry the TMax recipe into TRL's configuration.

These are the values a careless edit would change without any test noticing,
because nothing crashes when a trust region quietly stops being enforced or
advantages start being divided by their standard deviation again.
"""

from terminal_agents_rl import training


def _config(**overrides):
    return training._trainer_config(training.build(**overrides))


def describe_the_objective():
    def it_uses_no_reference_policy_because_tmax_sets_the_kl_coefficient_to_zero():
        assert _config().beta == 0.0

    def it_centres_advantages_within_a_group_without_dividing_by_their_spread():
        # Dividing by the group standard deviation reweights by task difficulty,
        # which is the bias Dr. GRPO identified and TMax's "centered" setting avoids.
        assert _config().scale_rewards == "none"

    def it_holds_the_learning_rate_flat():
        assert _config().lr_scheduler_type == "constant"

    def it_samples_at_full_temperature():
        assert _config().temperature == 1.0


def describe_correcting_for_the_sampler():
    def it_leaves_trls_own_vllm_correction_off_under_grpo_as_tmax_does():
        # TMax sets truncated_importance_sampling_ratio_cap to 0, i.e. disabled.
        assert _config(algorithm="grpo").vllm_importance_sampling_correction is False

    def it_leaves_it_off_under_dppo_because_dppo_replaces_it():
        assert _config(algorithm="dppo").vllm_importance_sampling_correction is False

    def it_carries_the_trust_region_settings_through_to_the_trainer():
        config = _config(algorithm="dppo", divergence="kl", divergence_threshold=0.05)
        assert config.divergence == "kl"
        assert config.divergence_threshold == 0.05


def describe_the_batch_shape():
    def it_makes_a_group_the_number_of_rollouts_per_task():
        assert _config(group_size=8).num_generations == 8

    def it_generates_one_batch_per_optimizer_step():
        config = _config(group_size=8, tasks_per_step=4)
        assert config.generation_batch_size == 32
        assert config.gradient_accumulation_steps == 32

    def it_bounds_the_agents_turns_rather_than_only_its_tokens():
        assert _config(max_turns=24).max_tool_calling_iterations == 24


def describe_fitting_on_one_card():
    def it_tells_vllm_to_serve_only_the_context_an_episode_can_reach():
        config = _config(max_completion_tokens=4096)
        assert (
            config.vllm_max_model_length
            == 4096 + training.RunSpec.model_fields["max_prompt_tokens"].default
        )

    def it_puts_vllm_to_sleep_during_the_optimizer_step():
        assert _config().vllm_enable_sleep_mode is True

    def it_colocates_vllm_with_the_trainer_rather_than_expecting_a_server():
        assert _config().vllm_mode == "colocate"

    def it_gives_a_larger_colocated_policy_a_larger_share_of_the_shared_card():
        # Only colocated policies take their share out of the trainer's card; a
        # dedicated server's share is the server's own business.
        small = _config(model="qwen3.5-2b").vllm_gpu_memory_utilization
        larger = _config(model="qwen3.5-4b").vllm_gpu_memory_utilization
        assert larger > small


def describe_where_vllm_runs():
    def it_colocates_a_small_policy_with_the_trainer_and_sleeps_it():
        config = _config(model="qwen3.5-2b")
        assert config.vllm_mode == "colocate"
        assert config.vllm_enable_sleep_mode is True

    def it_gives_a_large_policy_its_own_server_because_two_copies_do_not_fit():
        config = _config(model="qwen3.5-9b")
        assert config.vllm_mode == "server"
        assert config.vllm_server_port == 8100

    def it_lets_a_dedicated_server_take_most_of_its_own_card():
        from terminal_agents_rl import models

        assert models.CATALOG["qwen3.5-9b"].vllm_memory_fraction > 0.8


def describe_refusing_to_start_without_an_inference_server():
    def it_says_nothing_when_the_policy_does_not_need_one():
        assert training.require_inference_server(training.build(model="qwen3.5-2b")) is None

    def it_names_the_command_to_run_rather_than_only_the_failure():
        import pytest

        spec = training.build(model="qwen3.5-9b", inference_port=59999)
        with pytest.raises(RuntimeError, match="terminal-agent serve"):
            training.require_inference_server(spec)


def describe_loading_the_base_weights():
    def it_leaves_a_small_policy_for_trl_to_load_by_name():
        model, lora = training._policy(training.build(model="qwen3.5-2b"))
        assert model == "Qwen/Qwen3.5-2B"
        assert lora is not None

    def it_quantizes_only_the_size_that_cannot_otherwise_fit_one_card():
        assert training._quantization(training.build(model="qwen3.5-27b"))
        assert not training._quantization(training.build(model="qwen3.5-9b"))

    def it_uses_the_standard_qlora_setup_for_the_quantized_one():
        import torch

        config = training._quantization(training.build(model="qwen3.5-27b"))["quantization_config"]
        assert config.load_in_4bit
        assert config.bnb_4bit_quant_type == "nf4"
        assert config.bnb_4bit_use_double_quant
        assert config.bnb_4bit_compute_dtype is torch.bfloat16


def describe_the_precision_the_weights_are_held_in():
    def it_loads_the_policy_in_bfloat16_not_just_autocasts_to_it():
        # TRL's default is float32 weights, which for a 9B is 36 GB of
        # parameters before a single activation.
        assert _config().model_init_kwargs == {"dtype": "bfloat16"}
        assert _config().bf16 is True

    def it_leaves_the_setting_out_when_it_hands_trl_an_already_built_model(tmp_path):
        # TRL warns that it is ignoring `model_init_kwargs` in that case, which
        # reads like a misconfiguration and is not one.
        assert _config(model="qwen3.5-27b").model_init_kwargs is None


def describe_the_context_budget():
    def it_defaults_to_everything_the_policy_was_measured_to_handle():
        # A short budget is not the safe choice: a truncated episode scores zero
        # and looks, in the reward, exactly like a genuine failure.
        assert training.build(model="qwen3.5-2b").completion_budget == 65_536 - 4096

    def it_shrinks_for_the_policies_that_were_measured_to_fit_less():
        budgets = [training.build(model=m).completion_budget for m in ("qwen3.5-2b", "qwen3.5-9b")]
        assert budgets[0] > budgets[1]

    def it_still_takes_an_explicit_value():
        assert training.build(max_completion_tokens=2048).completion_budget == 2048

    def it_reaches_the_trainer():
        """The computed budget, not the raw optional field.

        These were once different values: the config was handed
        `max_completion_tokens`, which is None whenever a run does not name one,
        so the default budget never left the spec. TRL's tool-call loop compares
        that number against the episode length and died on the comparison --
        after the model and vLLM had loaded, which is an expensive way to find
        out. Asserting on the property alone cannot catch this; the assertion
        has to run through the call site.
        """
        from terminal_agents_rl import training

        spec = training.build(model="qwen3.5-2b")
        assert spec.completion_budget == 65_536 - 4096
        # The config carries the *turn* ceiling; the episode budget is restored
        # onto the trainer afterwards (see `describe_capping_a_single_turn`).
        assert _config(model="qwen3.5-2b").max_completion_length is not None

    def it_reaches_the_trainer_when_named_explicitly():
        assert _config(max_completion_tokens=2048).max_completion_length == 2048

    def it_refuses_a_context_the_policy_was_measured_not_to_fit():
        import pytest

        with pytest.raises(ValueError, match="measured to train on at most"):
            training.build(model="qwen3.5-9b", max_completion_tokens=60_000)

    def it_gives_the_agent_as_many_turns_as_tmax_does():
        assert training.build().max_turns == 64

    def it_tells_vllm_to_serve_exactly_that_context():
        spec = training.build(model="qwen3.5-4b")
        assert training._trainer_config(spec).vllm_max_model_length == spec.context_tokens


def describe_the_adapter_and_the_rate_it_learns_at():
    """Thinking Machines' conservative Qwen3.5 defaults.

    "LoRA Without Regret" found that rank 1 can suffice for its RL workloads;
    the Tinker Cookbook nevertheless defaults Qwen3.5 recipes to rank 32. We do
    the same until terminal-agent training has its own rank ablation.
    """

    def it_adapts_every_language_block_matrix_not_only_attention():
        """Raising the rank does not compensate for attention-only adapters."""
        assert _config().model_init_kwargs is not None  # config builds
        from terminal_agents_rl import training

        actual = training._lora_config(training.build()).target_modules
        assert set(actual) == set(training.QWEN35_LORA_TARGET_MODULES)

    def it_uses_tinkers_conservative_default_rank_and_scaling():
        from terminal_agents_rl import training

        assert training.build().lora.rank == 32
        assert training.build().lora.alpha == 32

    def it_learns_an_order_of_magnitude_faster_than_a_full_finetune():
        """TMax's 1e-6 is a full-finetune rate and is wrong for an adapter.

        Carried over unchanged it would train ten times too slowly, which reads
        as "LoRA underperforms" rather than as a mis-set learning rate.
        """
        from terminal_agents_rl import training

        assert training.build().learning_rate == 1e-5

    def it_reaches_the_trainer():
        assert _config().learning_rate == 1e-5


def describe_capping_a_single_turn():
    """TMax caps generation twice; TRL has one number for both.

    `--response_length 65536` bounds the episode and `--per_turn_max_tokens
    16384` bounds any one turn. TRL hands `max_completion_length` to the
    inference client as the per-call ceiling *and* checks the running total
    against it, so without this a single turn may spend the whole episode --
    61,440 tokens for a 2B at full context.
    """

    def it_builds_the_client_with_the_turn_ceiling():
        assert _config(model="qwen3.5-2b").max_completion_length == 16_384

    def it_never_lets_the_turn_cap_exceed_the_episode():
        """A short episode budget is the binding one."""
        assert _config(max_completion_tokens=4096).max_completion_length == 4096

    def it_gives_the_trainer_back_the_episode_budget():
        """The two readings happen at different times, which is the whole trick.

        The client keeps the turn ceiling it was built with; the rollout's
        cumulative check reads the attribute again and must see the episode's
        budget. A regression here is silent -- generation simply stops early --
        so it is asserted on the object the trainer actually consults.
        """
        from terminal_agents_rl import training

        spec = training.build(model="qwen3.5-2b")
        trainer = training._split_the_generation_budget(_TrainerStub(16_384), spec)
        assert trainer.max_completion_length == spec.completion_budget
        assert spec.completion_budget > 16_384


class _TrainerStub:
    """A trainer that only remembers the budget it was told."""

    def __init__(self, built_with: int) -> None:
        self.max_completion_length = built_with


def describe_waiting_for_the_other_ranks():
    """A multi-GPU run dies if a collective waits longer than `ddp_timeout`.

    Torch's default is 30 minutes, which is fine for ordinary training, where
    every rank does the same amount of work per step. It is not fine here.
    Episodes vary by more than an order of magnitude -- 64 turns of container
    work, each command allowed 180 seconds -- so a rank that finishes its group
    early waits at the next all-gather for however long the slowest episode
    elsewhere takes. A two-GPU run was killed by the NCCL watchdog after
    1,800,068 ms in `_ALLGATHER_BASE`, which is that default to the millisecond.
    """

    def it_allows_for_the_longest_episode_a_rank_could_be_running():
        from terminal_agents_rl import harness, training

        spec = training.build(model="qwen3.5-9b")
        worst_case = spec.max_turns * harness.TerminalAgentEnv.command_timeout_sec
        assert _config(model="qwen3.5-9b").ddp_timeout >= worst_case

    def it_is_well_past_the_default_that_killed_a_run():
        assert _config().ddp_timeout > 1800

    def it_grows_with_the_turn_budget():
        """More turns is a longer worst case, and the ceiling has to follow it."""
        short = _config(max_turns=8).ddp_timeout
        assert _config(max_turns=64).ddp_timeout > short
