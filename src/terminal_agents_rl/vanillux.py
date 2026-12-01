"""The TMax "vanillux" harness: what the policy sees, and what it may do.

TMax's agent surface, itself derived from mini-swe-agent: a system prompt, an
instruction template, one stateful ``bash`` tool per turn, output elided from
the middle rather than the end, and an episode the agent ends by echoing a
submit marker.

It lives apart from any framework because it has two consumers -- the TRL
environment in :mod:`terminal_agents_rl.harness` and the verifiers harness in
:mod:`terminal_agents_rl.verifiers_harness` -- and the one thing that must not
happen is the two backends showing a policy different prompts or truncating its
output differently. A recipe comparison across frameworks is only meaningful if
the agent surface is identical, so there is one definition of it.

Three properties matter for reproducing the recipe, and all three differ from a
stock bash harness:

* **The shell is stateful.** ``cd`` and ``export`` survive to the next turn. An
  agent that has to re-establish its working directory every turn spends its
  context on bookkeeping instead of the task.
* **Long output is elided from the middle, not the end.** A truncated command
  usually has its verdict in the last lines; keeping only the head throws away
  the exit status of the build you just ran.
* **The episode ends when the agent says so**, by echoing a submit marker,
  rather than only when it runs out of turns.

Sandboxes have no shared shell process to hold state, so statefulness is faked
the way TMax fakes it: a wrapper script restores the saved directory and
environment before each command and writes them back afterwards.

Prompt text is verbatim from ``rl_data/generator/vanillux_prompts.yaml``.
"""

from __future__ import annotations

from typing import Final

SUBMIT_MARKER: Final = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

SYSTEM_PROMPT: Final = """\
You are a helpful assistant that can interact with a computer.

Your response must include a THOUGHT section before your action where you
explain your reasoning. After the THOUGHT, you must call the `bash` tool
with EXACTLY ONE bash command (multiple commands chained with `&&` or `||`
count as a single action).

Failure to follow these rules — calling no tool, calling a tool other than
`bash`, or omitting the THOUGHT — will cause your response to be rejected.
"""

TASK_PREAMBLE: Final = "Please solve this task:\n\n"

WORKFLOW_GUIDANCE: Final = f"""

You can execute bash commands and edit files (with `sed`, `cat > file << 'EOF'`,
etc.) to implement the necessary changes.

## Recommended Workflow

This workflow should be done step-by-step so that you can iterate on your
changes and any possible problems.

1. Analyze the codebase / environment by finding and reading relevant files.
2. If applicable, create a script to reproduce the issue or expected behaviour.
3. Implement the change(s) by editing the source code or environment state.
4. Verify your fix works by running your script (or relevant test) again.
5. Test edge cases to ensure your fix is robust.
6. Submit your changes and finish your work by issuing the following command:
   `echo {SUBMIT_MARKER}`
   Do not combine it with any other command. After this command, you cannot
   continue working on this task.

## Important Rules

1. Every response must contain exactly one tool call to `bash`.
2. Directory and environment-variable changes ARE persistent across calls --
   you can `cd` and `export` and subsequent commands will see the change.
3. Long-running commands: wrap with `timeout`, e.g. `timeout 30 <command>`.
4. Interactive commands are not possible. Use `yes`/`no` piping or
   non-interactive flags as appropriate.
5. Output may be truncated. Use `head`, `tail`, `grep`, `sed -n 'A,Bp'`,
   etc. to filter large outputs.

## Useful command examples

### Create a new file:
`cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF`

### Edit files with sed:
`sed -i 's/old_string/new_string/g' filename.py`        # all occurrences
`sed -i '1s/old_string/new_string/' filename.py`         # first on line 1
`sed -i '1,10s/old_string/new_string/g' filename.py`     # lines 1-10

### View file content:
`nl -ba filename.py | sed -n '10,20p'`
"""

#: Sent when the policy calls no tool, or a tool other than `bash`. TMax's
#: harness answers a malformed turn with this rather than ending the episode,
#: so a model that has not yet learned the format still gets to recover -- and
#: for a small policy early in training that is most of the first turns.
FORMAT_ERROR_TEMPLATE: Final = f"""\
Format error: {{error}}

Please always provide EXACTLY ONE call to the `bash` tool. If you want to
end the task, please issue the command `echo {SUBMIT_MARKER}`
via the `bash` tool, with no other content in the command."""

TOO_LONG_HINT: Final = """\
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a
smaller number of lines selectively. If you're using grep or find and it
produced too much output, you can use a more selective search pattern.
If you really need to see something from the full command's output, you
can redirect output to a file and then search in that file."""

AFTER_SUBMIT: Final = (
    f"You already issued `{SUBMIT_MARKER}`, which ended the task. No further commands will run."
)

MAX_CHARS: Final = 10_000
HEAD_CHARS: Final = 5_000
TAIL_CHARS: Final = 5_000

CWD_FILE: Final = "/tmp/.terminal_agent_cwd"
ENV_FILE: Final = "/tmp/.terminal_agent_env"
OUT_FILE: Final = "/tmp/.terminal_agent_out"
WRAPPER: Final = "/tmp/.terminal_agent_bash"

# Restore, run, save.
#
# Two redirections keep a single command from hanging the whole episode:
#
# * stdin comes from /dev/null, so a command that waits for input (`cat`, an
#   apt prompt, a REPL) fails immediately instead of blocking until the
#   sandbox's deadline. A heredoc in the agent's own command overrides this.
# * stdout and stderr go to a file that is printed afterwards, so a process the
#   agent leaves running in the background inherits the *file*, not the exec
#   channel. Otherwise the channel stays open for as long as that process
#   lives, and the tool call never returns even though the command finished.
#
# `export -p` round-trips quoting correctly; a bare `env` dump would corrupt any
# variable whose value contains a newline or a quote.
WRAPPER_SOURCE: Final = f"""#!/bin/bash
set -a
source {ENV_FILE} 2>/dev/null || true
set +a
cd "$(cat {CWD_FILE} 2>/dev/null)" 2>/dev/null || true
eval "$1" < /dev/null > {OUT_FILE} 2>&1
_status=$?
export -p > {ENV_FILE} 2>/dev/null || true
pwd > {CWD_FILE}
cat {OUT_FILE}
exit $_status
"""


#: The one tool a vanillux turn may call.
#:
#: TMax's own schema describes this as "Execute a bash command. Each command
#: runs in a new subshell", which contradicts the instance template three
#: paragraphs later -- that one tells the model `cd` and `export` persist, and
#: the wrapper below makes sure they do. The description is the stale half, so
#: this says what the harness actually does. A model told its shell is
#: stateless re-establishes its working directory every turn and spends the
#: context on bookkeeping.
BASH_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Run one bash command in a persistent shell. The working directory and "
            "any exported variables carry over to your next command. Output ends "
            "with the command's exit code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to execute."}
            },
            "required": ["command"],
        },
    },
}


def instruction(task: str) -> str:
    """The user turn: the task, then the workflow the recipe prescribes."""
    return TASK_PREAMBLE + task.rstrip() + WORKFLOW_GUIDANCE


def truncate(output: str) -> str:
    """Keep the head and the tail of over-long output, and say what was dropped."""
    if len(output) <= MAX_CHARS:
        return output
    elided = len(output) - HEAD_CHARS - TAIL_CHARS
    return (
        f"{TOO_LONG_HINT}\n\n"
        f"---- HEAD ({HEAD_CHARS} chars) ----\n"
        f"{output[:HEAD_CHARS]}\n"
        f"---- {elided} chars elided ----\n"
        f"---- TAIL ({TAIL_CHARS} chars) ----\n"
        f"{output[-TAIL_CHARS:]}"
    )
