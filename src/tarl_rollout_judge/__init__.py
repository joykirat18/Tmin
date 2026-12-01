"""verifiers judge plugin `tarl-rollout-judge`: a Luna checklist judge that shapes the
verifier's reward of rewarded rollouts. See terminal_agents_rl.rollout_judge.plugin."""

from terminal_agents_rl.rollout_judge.plugin import plugin_class

RolloutJudgeConfig, RolloutJudgePlugin = plugin_class()

__all__ = ["RolloutJudgePlugin"]
