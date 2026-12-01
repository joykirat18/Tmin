"""Submission-gated Harbor tasks, exclusively for Vanillux v2."""

from terminal_agents_rl import verifiers_taskset
from terminal_agents_rl.vanillux_v2_budget import INFO_KEY
from terminal_agents_rl.verifier_result import INFO_KEY as VERIFIER_INFO_KEY
from terminal_agents_rl.verifier_result import VerifierRecord


def task_class():
    from verifiers.v1.errors import TaskError
    from verifiers.v1.task import Task
    from verifiers.v1.tasksets.harbor.taskset import HarborData
    from verifiers.v1.utils.decorators import reward

    from terminal_agents_rl.verifiers_scoring import StrictHarborTask

    class SubmissionData(HarborData):
        submission_contract: str = INFO_KEY
        score_unsubmitted: bool = False
        """Verify, and keep the reward of, an episode that never submitted.

        Training leaves this off: an unsubmitted episode scores zero and its
        verifier never runs. Evaluation turns it on to grade the way the Harbor
        TB-Lite evaluations it is compared with did, where an agent that ran
        out of turns or time is still scored on what it left behind.
        """

    class SubmittedHarborTask(StrictHarborTask, Task[SubmissionData]):
        def should_grade(self, trace):
            # `submitted` runs first so missing harness metadata still raises.
            return submitted(trace) or self.data.score_unsubmitted

        async def finalize(self, trace, runtime):
            if self.should_grade(trace):
                await super().finalize(trace, runtime)

        @reward(weight=1.0)
        async def solved(self, runtime, trace):
            if not self.should_grade(trace):
                trace.info[VERIFIER_INFO_KEY] = VerifierRecord(
                    status="skipped", reason="not_submitted"
                ).model_dump(mode="json")
                return 0.0
            return await super().solved(runtime, trace)

        def defer_scoring(self):
            raise TaskError("Vanillux v2 currently requires shared verifier scoring")

    return SubmittedHarborTask, SubmissionData


def submitted(trace):
    from verifiers.v1.errors import TaskError

    outcome = trace.info.get(INFO_KEY)
    if outcome is None:
        raise TaskError("submission-aware tasks require the Vanillux v2 harness outcome")
    if outcome.get("auto_submitted") is True:
        return True
    return outcome.get("submitted") is True and outcome.get("termination_reason") == "submitted"


def taskset_class():
    from verifiers.v1.taskset import Taskset

    base = verifiers_taskset.taskset_class()
    task_cls, data_cls = task_class()

    class SubmissionConfig(base.Config):
        score_unsubmitted: bool = False
        """Grade episodes that never submitted; see ``SubmissionData``."""

    class SubmissionTaskset(base, Taskset[task_cls, SubmissionConfig]):
        Config = SubmissionConfig

        def load(self):
            for task in super().load():
                if task.data.verifier is not None:
                    raise ValueError("Vanillux v2 requires shared verifier tasks")
                data = data_cls.model_validate(
                    task.data.model_dump() | {"score_unsubmitted": self.config.score_unsubmitted}
                )
                yield task_cls(data, task.config)

    return SubmissionTaskset
