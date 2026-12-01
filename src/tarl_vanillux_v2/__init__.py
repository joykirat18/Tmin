"""Opt-in Vanillux v2 harness and submission-aware taskset."""

from terminal_agents_rl import verifiers_harness_v2, verifiers_runtime, verifiers_taskset_v2

verifiers_runtime.register()

VanilluxV2Harness = verifiers_harness_v2.harness_class()
SubmissionTaskset = verifiers_taskset_v2.taskset_class()

__all__ = ["VanilluxV2Harness", "SubmissionTaskset"]
