"""verifiers judge plugin `tarl-task-rubric-judge`: grades every rollout against its task's own
rubric. See terminal_agents_rl.task_rubric_plugin."""

from terminal_agents_rl.task_rubric_plugin import plugin_class

TaskRubricJudgeConfig, TaskRubricJudgePlugin = plugin_class()

__all__ = ["TaskRubricJudgePlugin"]
