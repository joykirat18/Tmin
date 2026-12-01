"""The vanillux harness as a TRL Harbor environment.

The agent surface itself -- prompts, truncation, the stateful shell wrapper --
is :mod:`terminal_agents_rl.vanillux`, shared with the verifiers harness so both
backends show the policy the same thing. This is the TRL binding: a persistent
shell in a Harbor sandbox, exposed as a single ``bash`` tool.
"""

from __future__ import annotations

import re
import shlex
import time
from pathlib import Path

from trl.experimental.harbor import HarborEnv

from terminal_agents_rl import progress
from terminal_agents_rl.vanillux import (
    AFTER_SUBMIT,
    CWD_FILE,
    ENV_FILE,
    SUBMIT_MARKER,
    TASK_PREAMBLE,
    WORKFLOW_GUIDANCE,
    WRAPPER,
    WRAPPER_SOURCE,
    truncate,
)


class TerminalAgentEnv(HarborEnv):
    """A persistent shell in a Harbor sandbox, exposed as a single ``bash`` tool."""

    PROMPT_SUFFIX = WORKFLOW_GUIDANCE

    #: Seconds a single command may run before the sandbox kills it.
    command_timeout_sec: int = 180

    def reset(self, task_dir: str | None = None, **kwargs) -> str:
        # An episode that was already running ended by exhausting its turns --
        # `bash` is never called again, so this is the only place that knows.
        self._end_episode("turns")
        self._submitted = False
        instruction = TASK_PREAMBLE + super().reset(task_dir=task_dir, **kwargs)
        self._episode = progress.Episode(Path(task_dir).name if task_dir else "?")
        return instruction

    def close(self, **kwargs):
        self._end_episode("turns")
        return super().close(**kwargs)

    def _end_episode(self, reason: str) -> None:
        episode = getattr(self, "_episode", None)
        if episode is not None:
            episode.finish(reason)
            self._episode = None

    def bash(self, command: str) -> str:
        """
        Run one bash command in a persistent shell and return its output.

        The working directory and any exported variables carry over to your next
        command. Output ends with the command's exit code. Finish the task with
        `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` on its own.

        Args:
            command: The shell command to run.

        Returns:
            The command's combined stdout and stderr, then `(exit_code=N)`.
        """
        if getattr(self, "_submitted", False):
            return AFTER_SUBMIT
        started = time.monotonic()
        submitting = SUBMIT_MARKER in command
        self._submitted = submitting
        output = self._run(self._shell(command))
        episode = getattr(self, "_episode", None)
        if episode is not None:
            episode.turn(time.monotonic() - started, _exit_code(output), len(output))
            if submitting:
                self._end_episode("submitted")
        return output

    # ── sandbox plumbing ────────────────────────────────────────────────────
    # `_env` and `_run` are HarborEnv's; we reach for `_env.exec` rather than
    # its `_exec` helper because we need the exit code and our own truncation.

    async def _setup(self) -> None:
        """Install the wrapper and seed its state with the image's own working directory."""
        script = WRAPPER_SOURCE.replace("'", "'\\''")
        await self._env.exec(
            f"printf '%s' '{script}' > {WRAPPER} && chmod +x {WRAPPER}"
            f" && pwd > {CWD_FILE} && export -p > {ENV_FILE}",
            timeout_sec=30,
        )

    async def _shell(self, command: str) -> str:
        result = await self._env.exec(
            f"{WRAPPER} {shlex.quote(command)}", timeout_sec=self.command_timeout_sec
        )
        output = (result.stdout or "") + (result.stderr or "")
        return f"{truncate(output)}\n(exit_code={result.return_code})".lstrip("\n")


_EXIT_CODE = re.compile(r"\(exit_code=(-?\d+)\)\s*$")


def _exit_code(output: str) -> int | None:
    """The exit status the harness appended, for the progress log.

    Read back out of the text rather than threaded through `_shell`, so that
    recording it cannot change what the model is shown.
    """
    match = _EXIT_CODE.search(output)
    return int(match.group(1)) if match else None
