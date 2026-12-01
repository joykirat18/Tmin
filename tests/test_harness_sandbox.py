"""The harness against a real broker-provided sandbox.

Marked `broker` because it starts a container. Run with:

    uv run pytest -m broker
"""

import pytest

from terminal_agents_rl import broker, harness, suites

pytestmark = [
    pytest.mark.broker,
    # `just check` has to pass on a machine with no broker running, so this
    # skips rather than fails there. It is still the only test that proves the
    # shell wrapper works, so do not let it skip silently on a machine that
    # does have one.
    pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    ),
]


@pytest.fixture(scope="module")
def sandbox():
    """A live harness attached to the simplest bundled task."""
    broker.register()
    env = harness.TerminalAgentEnv(environment_type=broker.ENVIRONMENT_TYPE)
    task = next(t for t in suites.get("dev").tasks if t.name == "write-marker")
    env.reset(task_dir=str(task.path))
    yield env
    env._run(env._stop())


def describe_the_shell_the_agent_talks_to():
    def it_runs_a_command_and_reports_its_exit_code(sandbox):
        assert "(exit_code=0)" in sandbox.bash("echo hello")

    def it_reports_a_failing_commands_exit_code_too(sandbox):
        assert "(exit_code=1)" in sandbox.bash("false")

    def it_keeps_the_working_directory_between_commands(sandbox):
        sandbox.bash("mkdir -p /tmp/somewhere && cd /tmp/somewhere")
        assert "/tmp/somewhere" in sandbox.bash("pwd")

    def it_keeps_exported_variables_between_commands(sandbox):
        sandbox.bash("export HARNESS_CHECK=persisted")
        assert "persisted" in sandbox.bash("echo $HARNESS_CHECK")

    def it_returns_promptly_from_a_command_that_would_wait_for_input(sandbox):
        # `cat` with no argument reads stdin. Inheriting the exec channel's stdin
        # would block here until the sandbox deadline.
        assert "(exit_code=" in sandbox.bash("cat")

    def it_returns_promptly_when_the_agent_leaves_a_process_running(sandbox):
        # The background process inherits the output *file*, not the exec
        # channel, so the call does not wait for it to exit.
        assert "(exit_code=0)" in sandbox.bash("(sleep 60 &) ; echo started")

    def it_refuses_further_commands_after_the_submit_marker(sandbox):
        sandbox.bash(f"echo {harness.SUBMIT_MARKER}")
        assert "already issued" in sandbox.bash("echo still here")
