"""The tool surface the policy sees.

The surface itself lives in `vanillux`, shared with the verifiers harness; this
file covers it together with the TRL environment that presents it.
"""

from terminal_agents_rl import harness, vanillux


def describe_truncating_long_command_output():
    def it_leaves_short_output_exactly_as_it_was():
        assert vanillux.truncate("total 4\nfile.txt") == "total 4\nfile.txt"

    def it_keeps_the_tail_because_the_verdict_is_usually_at_the_end():
        output = "noise\n" * 4000 + "FAILED: 3 tests"
        assert "FAILED: 3 tests" in vanillux.truncate(output)

    def it_keeps_the_head_too():
        output = "BUILD LOG START\n" + "noise\n" * 4000
        assert "BUILD LOG START" in vanillux.truncate(output)

    def it_says_how_much_it_dropped_rather_than_silently_eliding():
        truncated = vanillux.truncate("x" * 30_000)
        assert "20000 chars elided" in truncated


def describe_the_prompt_the_agent_receives():
    def it_tells_the_agent_the_shell_keeps_its_working_directory():
        assert "persistent" in harness.TerminalAgentEnv.PROMPT_SUFFIX

    def it_names_the_marker_that_ends_the_episode():
        assert vanillux.SUBMIT_MARKER in harness.TerminalAgentEnv.PROMPT_SUFFIX

    def it_demands_reasoning_before_every_action():
        assert "THOUGHT" in vanillux.SYSTEM_PROMPT


class _OfflineEnv(harness.TerminalAgentEnv):
    """A `TerminalAgentEnv` with the sandbox swapped for a recorder."""

    def __init__(self):
        self._submitted = False
        self.commands: list[str] = []

    def __del__(self):
        """This env never had a sandbox or an event loop, so there is nothing to tear down."""

    def _run(self, value):
        return value

    def _shell(self, command):
        self.commands.append(command)
        return f"ran: {command}\n(exit_code=0)"


def describe_submitting():
    def it_still_runs_the_command_that_carries_the_marker():
        env = _OfflineEnv()
        env.bash(f"echo {vanillux.SUBMIT_MARKER}")
        assert env.commands == [f"echo {vanillux.SUBMIT_MARKER}"]

    def it_refuses_further_commands_afterwards_so_the_episode_really_ends():
        env = _OfflineEnv()
        env.bash(f"echo {vanillux.SUBMIT_MARKER}")
        assert "already issued" in env.bash("ls")
        assert len(env.commands) == 1

    def it_keeps_running_commands_until_the_agent_submits():
        env = _OfflineEnv()
        env.bash("ls")
        env.bash("cat file")
        assert env.commands == ["ls", "cat file"]


def describe_the_persistent_shell_wrapper():
    def it_reads_from_devnull_so_an_interactive_command_cannot_hang_the_episode():
        assert "< /dev/null" in vanillux.WRAPPER_SOURCE

    def it_captures_output_to_a_file_so_a_background_process_cannot_hold_the_channel_open():
        source = vanillux.WRAPPER_SOURCE
        assert f"> {vanillux.OUT_FILE} 2>&1" in source
        assert f"cat {vanillux.OUT_FILE}" in source

    def it_restores_the_working_directory_and_environment_before_each_command():
        source = vanillux.WRAPPER_SOURCE
        assert source.index(f"source {vanillux.ENV_FILE}") < source.index('eval "$1"')
        assert source.index(f"cat {vanillux.CWD_FILE}") < source.index('eval "$1"')

    def it_saves_them_again_afterwards_so_the_next_command_sees_them():
        source = vanillux.WRAPPER_SOURCE
        assert source.index('eval "$1"') < source.index(f"export -p > {vanillux.ENV_FILE}")
        assert source.index('eval "$1"') < source.index(f"pwd > {vanillux.CWD_FILE}")

    def it_reports_the_commands_own_exit_status_not_the_bookkeepings():
        assert vanillux.WRAPPER_SOURCE.rstrip().endswith("exit $_status")
