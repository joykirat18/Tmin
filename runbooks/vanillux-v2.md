# Vanillux v2

Vanillux v2 is an opt-in prime-rl/verifiers harness. The existing
`tarl-terminal` harness, TRL agent, Harbor evaluation agent, and historical
experiment configurations retain their original behavior.

Select **both** the v2 taskset and harness in a new configuration:

```toml
[env.taskset]
id = "tarl-vanillux-v2"
suite = "dev"

[env.agent.harness]
id = "tarl-vanillux-v2"
max_steps = 64
agent_budget_sec = 1140
final_response_sec = 120
cleanup_reserve_sec = 30
command_timeout_sec = 180
command_overhead_sec = 5

[env.agent.timeout]
rollout = 1200
```

Adapt the table prefixes to the run's environment configuration. The harness
validates that the resolved framework deadline exceeds the local budget plus
cleanup reserve. If a framework `max_turns` is set, it must allow all harness
turns, including submission. These checks use the framework's precedence:
agent timeout override first, otherwise the task's timeout. An unset hard
deadline is rejected. Nonfinite, nonpositive, and impossible reserves are
rejected. The command timeout is capped below the broker client's 300-second
read timeout, including the ten-second kill grace.

## Submission and reward

The policy must issue exactly `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
through its single `bash` tool call. Surrounding whitespace is allowed; marker
substrings, combined shell commands, and plain-text claims of completion are
not submissions. The submission command is a model action recorded by normal
interception, but is not executed in the sandbox.

An explicit submission received within budget permits the ordinary Harbor
verifier. Exhausting turns or wall-clock time without submission skips artifact
collection and verification and earns zero, even if the artifact would pass.
Malformed actions get format feedback. Nonzero command exits, including timeout
statuses, get tool feedback. Provider and broker exceptions propagate through
the framework's error path and remain excluded from training. The hard
framework timeout remains an infrastructure/error backstop; it is not converted
to zero. This version supports shared verifier tasks; separate-verifier tasks
are rejected at load time to prevent a second grading path bypassing submission.

Clean budget-zero traces keep the existing sampled-token masks and logprobs.
The existing group-relative algorithm gives them negative advantages in mixed
success/zero groups. All-zero groups still have zero advantages and remain dead.
No trainer or loss changes are needed.

## Budget mechanics and evidence

The local clock starts at agent launch, after setup. Initial system and user
prompts are unchanged from v1; the existing user instructions already explain
submission. The historical `final_response_sec` setting now specifies a one-time
time-warning threshold, not an exclusive submission reserve. Before a model
request within that window, a user-role notice permits continued work and
reminds the agent to submit before the deadline. Only the actual last turn
gets a final-action warning. In-flight model requests are not interrupted at
the warning threshold; all model operations share the local deadline.
Expiry ends with valid zero without another request. No response, tool call, token,
or logprob is manufactured for a timed-out request.

At command launch, the timeout is the lesser of the configured command limit
and remaining time minus the ten-second broker kill
grace, and command response overhead. When that leaves less than one second,
the command is not launched and the model gets feedback. The harness awaits
the broker's result; cancelling the client would not kill the remote command.

Broker protocol v1 uses `timeout -s TERM -k 10 ... sh -lc ...` in the inspected
source. Through the persistent wrapper an intermediate shell can exit with 124
even when a child ignores TERM. Exit 124 therefore does not prove that all
descendants are gone. Sandbox teardown is the final cleanup, particularly for
detached descendants. A broker that hangs beyond its response overhead can
still trip the framework backstop: that is an error, not a valid timeout zero.

`trace.info.vanillux_v2` records the version, `termination_reason` (`submitted`,
`turn_limit`, `time_limit`, `context_limit`, or `infrastructure_error`), explicit `submitted`,
elapsed/model/tool seconds, received completion-token usage, reasoning tokens
when the provider supplies them, warning steps/times, and each launched
command's duration, timeout, status and exit code. Numeric metrics live under
`vanillux_v2/`. Intercepted model-call timing and usage remain on the existing
trace. Usage from an interrupted request may be unavailable; received usage is
a lower bound, not a reconstruction of tokens sampled remotely.

Wall-clock waiting counts toward the objective, including provider waiting.
These records support audits of slow rollouts; they do not perfectly attribute
latency to policy behavior versus provider load. Closing the interception session
cancels its outstanding handlers; a remote provider may have performed work
before cancellation. The final warning reserves response time, not a guarantee
that a silent provider will answer.

## Evaluation contract

`terminal-agent eval` (Harbor) and the evaluation runners in
`experiments/eval_*` (this harness through verifiers) apply the same agent
contract, with small differences in how tasks are loaded and scored. The paper's
numbers come from the `experiments/eval_*` runners.

## Optional context guard

For the text-only train-client path, set `context_window_tokens` to the serving
model's actual limit (65,536 in every paper run), `context_warning_tokens=16384`, and
`context_response_tokens=1024` in the harness configuration. The guard is
disabled when the window is unset; enabling it with a non-train client is
rejected rather than estimating with a different tokenizer.

Before each model request, the guard uses the same renderer configuration and
sampled-prefix bridge as TrainClient. It counts the prompt once normally,
recounting only after a new warning or output truncation. Full rendering is a
fallback when the sampled prefix cannot be bridged. A one-time user notice
arrives when remaining context reaches the warning threshold; the agent may
continue working and submit later. No sampling setting is modified: the
framework retains its configured response cap, and vLLM stops generation at
the model context limit.

Large new tool observations are visibly shortened, retaining their head and
tail, to try to leave the response allowance plus 256 tokens for warning
overhead. Earlier history and sampled responses are not rewritten. This is
not compaction and cannot recover space already consumed by model output.
If the next prompt has no room for another token, the harness makes no provider
request and returns an unsubmitted `context_limit` zero. Other provider errors
still propagate; no generic 400-to-zero conversion is used.

Context accounting is inside the local wall-clock deadline. Its prompt sizes,
remaining capacity, warning issuance, clipping, and elapsed accounting time
are recorded under `trace.info.vanillux_v2.context`. The window must match the
server.

## Opt-in auto-submission

Set `auto_submit = true` in the harness configuration to grade an episode that
ran out of turns, time or context before submitting. The verifier runs on what
the episode left in the sandbox, `trace.info.vanillux_v2.auto_submitted`
records that no submission was made, and `vanillux_v2/auto_submitted` tracks
the rate. `submitted` still means an explicit submission and
`termination_reason` still says why the episode stopped. Infrastructure errors
are never auto-submitted. The final-turn, time and context warnings still ask
for submission but no longer say an unsubmitted episode scores zero.

This differs from the taskset's `score_unsubmitted`, which grades every
unsubmitted episode and exists for evaluation parity with Harbor.

`model_retries` (default 0) sets the client's retries for a failed generation.
Full-finetune runs need it: the engines refuse requests while a whole-model
weight broadcast loads. Retries stay inside the local deadline.

## Opt-in original submission compatibility

Set `submission_mode = "output_marker"` in the v2 harness configuration to
recognize `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` in executed command output,
as the original TMax harness does. The default remains `"exact_command"`.
This accepts quoted and compound submissions such as
`cd /home/user && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
Detection uses stdout/stderr before observation truncation; the command must
actually execute and emit the marker. It also accepts incidental marker output,
matching the old contract rather than attempting to infer intent. Multi-call
responses remain rejected: this option changes only submission recognition.

The mode is recorded in `trace.info.vanillux_v2.submission_mode`.

## Tests

`just check` runs the deterministic fake-client/clock tests with pytest-describe
and pytest-spec, as well as Ruff and the complexity ceiling of 10.
`tests/test_verifiers_v2.py` adds task scoring, framework lifecycle, training
sample/advantage, and real broker timeout/teardown tests in prime-rl's environment.
Run `just doctor` before broker tests; no GPU is needed for these tests.
The existing `just check-verifiers` selection includes them.

When the shared prime-rl environment lacks pytest-spec, use an isolated
`uv run --no-sync --with pytest-spec --with pytest-describe` overlay in
`third_party/prime-rl`, with `UV_PROJECT_ENVIRONMENT="${PRIME_RL_VENV:-.venv}"`.
Set `PYTHONPATH` to this checkout's `src`, its prime-rl/verifiers sources, and
the installed broker source if necessary, rather than repointing shared
editable installations beneath a live run.
