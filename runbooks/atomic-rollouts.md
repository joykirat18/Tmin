# Atomic rollouts

`screening.screen` fills a durable task/repeat grid. It owns repeat expansion,
stable request identity, settings validation, persistence, and resumption. Use it
for screening collections; use the lower-level atomic executor when the caller
already has an explicit sequence of independent requests.

The domain types in `rollouts.py` have no verifiers dependency. The executor accepts
an async callable, making concurrency and failure behavior testable without a model.
`verifiers_rollouts.VerifiersRunner` adapts an existing `EnvClient` in prime-rl's
environment. The server determines the harness, taskset, and runtime; each request
supplies task data, model, client configuration, and sampling settings.

## Screening a task/repeat grid

```python
from terminal_agents_rl.screening import Evaluator, ScreeningTask, screen
from terminal_agents_rl.verifiers_rollouts import VerifiersInput, VerifiersRunner, verifiers_codec

# Register plugins, start the environment server, and connect env_client first.
# These settings must describe the actual evaluator, including pinned revisions.
evaluator = Evaluator(
    run=VerifiersRunner(env_client),
    codec=verifiers_codec(),
    settings={
        "model_revision": model_revision,
        "environment": resolved_env_config,
        "sampling": resolved_sampling,
        "code_revision": code_revision,
    },
    timeout_sec=1200,
)
tasks = [
    ScreeningTask(
        id=f"{suite_name}:{task.data.name}",
        input=VerifiersInput(
            task_data=task.data.model_dump(mode="json"),
            model=model_name,
            client=client_config,
            sampling=sampling_config,
        ),
    )
    for task in selected_tasks
]
try:
    receipt = await screen(
        collection=collection_dir,  # verified global shared workspace
        tasks=tasks,
        evaluator=evaluator,
        repeats=12,
        concurrency=24,
    )
finally:
    await env_client.close()
```

The public call returns a `ScreeningRun` receipt with `collection`,
`total_requests`, and `executed_now`. Completion means every recorded request has
a saved outcome, **not** that every task scored successfully. `Returned` episodes
may contain verifier errors; `Failed` records execution errors. Filtering and
quality summaries are separate consumers of those records.

The contract is append-only:

- `repeats=12` means twelve total cells per supplied task, indexed 0 through 11.
  Repeating the call does not add twelve more. Raising it to 16 adds indices
  12 through 15, preserving all existing request and result bytes.
- Task IDs are collection-wide identities, independent of selection order. Adding
  tasks adds rows. Duplicate IDs within a call are rejected, even with equal inputs.
- Lowering repeats or omitting tasks does not remove cells. Every previously
  recorded pending cell is still executed. An empty task list resumes recorded
  work without adding any. Execution order is unspecified, not a task-number cursor.
- Model/harness/sampling/provenance settings and the execution timeout are
  immutable. Changing concurrency is allowed. Changing task inputs under the same
  ID is rejected before publishing any new requests in that batch.
- Saved failures are terminal cells, not automatic retries. Unsaved or cancelled
  cells execute again on resume. The collection writer lock spans the entire call.
- If interrupted while recording the plan, resubmit the full selection and repeat
  count: publication can leave a partial batch. Passing an empty list only resumes
  requests that were successfully recorded.

The module cannot discover whether a remote endpoint changed its model or whether
files behind a task path changed. Pin task contents and record their revision or
digest in the input, and provide truthful evaluator settings. Do not mutate inputs
or settings during the call. Keep credentials out of both persisted settings and
inputs; use credential environment-variable names. The caller owns server/client
lifetime, task loading, and shared-mount verification. The module does not start
inference servers, allocate GPUs, or modify Harbor/Prime-RL.

Screening collections use the same store format below, with a versioned screening
manifest and JSON-encoded `[task_id, repeat]` request IDs. An older manually planned
atomic collection is not automatically migrated into this namespace. To consume
the saved episodes without duplicating file-layout knowledge:

```python
from terminal_agents_rl.rollout_store import open_store

with open_store(collection_dir, evaluator.manifest(), evaluator.codec) as store:
    requests_by_id = {request.id: request for request in store.iter_requests()}
    for result in store.iter_results():
        coordinates = requests_by_id[result.request_id].metadata
        # coordinates["task"], coordinates["repeat"], result
```

This low-level reader uses the existing store and therefore acquires its writer
lock. Prefer the read-only view below for task summaries.

`tests/test_screening.py` exercises the public call with the real file store,
including cancellation, expansion, conflicts, deadlines, and concurrency.
`tests/test_verifiers_rollouts.py` additionally sends the generated cells through
the real `EnvClient` transport to a controlled responder and round-trips errored
episodes through persistence. These tests need no model or sandbox; they do not
measure screening throughput or replace a live-agent pilot.

## Real-agent smoke launcher

`screening_smoke` exercises the public screening interface with a local model
server and the Vanillux v2 harness. After verifying the shared `workspace/` mount
and running `just doctor`, use the pinned model and task paths in
[`configs/screening-smoke.toml`](../configs/screening-smoke.toml):

```bash
UV_PROJECT_ENVIRONMENT="$PRIME_RL_VENV" uv run --no-sync --project third_party/prime-rl \
  python -m terminal_agents_rl.screening_smoke configs/screening-smoke.toml
```

The model must already be downloaded to the configured `model_path`. The launcher
copies task fixtures into a unique shared-workspace directory, records task hashes,
model revision, resolved configuration and code provenance, and manages one model
server across all phases. It saves one cell, interrupts the remaining first-repeat
work, resumes it with a fresh environment server, extends to two total repeats,
then repeats the same request as a no-op. Saved result bytes must remain unchanged.
This is cooperative cancellation/reopening, not a process-kill or host-failure test.

Outputs include `phases.json`, `summary.md`, `timings.json`, `server-ready.json`,
`server.log`, `pilot.log`, and the durable `collection/`. Model startup is measured
separately from execution. Defaults deliberately limit the smoke to three tasks,
concurrency two, eight agent turns and a 90-second agent budget: these are plumbing
checks, not training-quality estimates or a capacity benchmark. Each invocation
creates a new smoke collection; the reusable `screen()` API above is what resumes
an existing collection.

For one attempt on a historically solved task, use
[`configs/screening-known-solved.toml`](../configs/screening-known-solved.toml)
with the same command. It sets `exercise_grid = false`, selects one task from
an earlier run's successful trajectories, and allows 64 turns / 300 seconds for submission.
The historical model was Qwen3.5-2B; this check independently runs the published
TMax-2B checkpoint, without passing any historical solution to the agent.

## Read-only collection view and task summary

In prime-rl's environment:

```python
from pathlib import Path
from terminal_agents_rl.verifiers_collection import read_verifiers_collection

view = read_verifiers_collection(Path("workspace/oracle-tests/run-jM5DCo/collection"))
print(view.render())
for task in view.tasks:
    scoring = task.durations("scoring")  # count, minimum, median, maximum; or None
    for cell in task.cells:
        # Stable request ID and repeat, optional assessment, elapsed_sec,
        # execution_failed and deadline_exceeded. Assessment retains reward,
        # error kinds/messages and measured phases, without loading trajectories
        # into the returned view.
        pass
```

Actual saved oracle results (not a policy evaluation):

| Task | Done / requested | Pending | Scored | Unscorable | Rewards (count) | Elapsed s p50 / max | Issues (cells) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| count-lines | 3 / 3 | 0 | 3 | 0 | 1 × 3 | 3.2 / 3.9 | — |
| write-marker | 3 / 3 | 0 | 3 | 0 | 1 × 3 | 3.6 / 3.9 | — |

The view hides filenames, serialization, joins, coordinate validation and
aggregation. It retains one compact cell per request and streams episode payloads
one at a time. The manifest is available as `view.manifest`. Tasks and repeats are
sorted deterministically; non-contiguous repeats remain explicit rather than
inventing cells. Both screening collections and older atomic collections with
`task`/`repeat` metadata are supported. Missing or duplicate coordinates, orphan
results and corrupt files raise errors; they are not task failures or rewards.

Reading opens only existing files, takes a shared lock on the existing lock inode,
and never creates a collection, repairs data, or publishes records. Multiple readers
can coexist. An active writer raises `CollectionBusy`; read between screening calls.
This is a consistent snapshot, not a live dashboard. Counts cover recorded requests,
not any plan that crashed before its requests were published. Unpublished `.tmp`
fragments are ignored. Paths containing symlinks are rejected.

`completed = scored + unscorable` and `requested = completed + pending`. An
execution exception is unscorable. For the single-agent verifiers adapter, a score
requires exactly one trace, successful episode/trace status, and a nonempty, fully
populated, finite reward record. The score is the weighted reward sum. Scored zero
is not unscorable. Missing/partial/non-finite rewards and unsupported trace counts
are unscorable with diagnostic issues. Historical errors on an otherwise successful,
scored episode remain visible; error counts count affected cells, not repeated copies
of an error. No task-selection threshold is imposed by the view.

**A recorded score alone is not proof that verification ran.** Older collections
used upstream HarborTask's fallback of 0.0 for missing/unreadable/empty reward.txt
and some parse failures. Those saved zeros remain ambiguous. New project tasksets
use strict scoring and explicit verifier provenance, described below. Vanillux v2
still intentionally awards zero for non-submission without running the verifier.

Durations expose `elapsed` (executor wall duration, excluding its admission queue),
`boot`, `setup`, `agent`, `finalize`, and `scoring`. Phase samples require a completed
timestamp span. Unknown/unfinished phases remain absent, not zero; distribution
counts show coverage. Boot is not a separate Docker-build measurement. Scoring
includes task scoring overhead, not just verifier subprocess time. Phase totals need
not equal elapsed time; these are observations, not a reconstructed critical path.

For other backends, `collection_view.read_collection(path, codec=..., assess=...)`
accepts a pure output-to-`Assessment` adapter. Aggregation and rendering remain
backend-independent in `collection_summary.py`. Error messages can contain sensitive
task output; the default table renders kinds only, while cell details retain messages.

## Strict verifier scoring

Both `tarl-terminal` and `tarl-vanillux-v2` now use the project-owned
`StrictHarborTask`. It inherits the upstream lifecycle and staging (including removal
of stale reward files), replacing only `run_verifier`. No upstream code is patched.
This changes task scoring in training as well as screening: invalid artifacts become
framework scoring errors rather than fabricated negative rewards. Existing valid
scores, JSON named rewards and JSON metrics accompanying a `reward` key are preserved.

- Run the verifier and retain its exit status and bounded stdout/stderr tails.
- Select `reward.json` if present, otherwise `reward.txt`. A present but invalid or
  unreadable JSON artifact never falls back to text. Missing both is an error.
- Read with the existing 1 MiB runtime cap; parse a finite scalar or nonempty JSON
  mapping of finite numeric scores. Empty text, malformed content and NaN/Inf raise.
- A nonzero verifier exit with a valid artifact is still scored: test runners can
  exit nonzero for a legitimate negative verdict. Its exit status remains visible
  as `VerifierExitNonzero` in the collection summary.
- Exceptions propagate into the framework's existing TaskError/SandboxError path.
  The reward slot remains unscored, and the rollout lifecycle returns a failed
  episode rather than cancelling sibling work. Cancellation is propagated too.

`trace.info["tarl_verifier"]` holds a version-1 `VerifierRecord`: status, reason,
exit code, selected reward filename, duration and the last 4,000 characters of each
output stream. Status is `running`, `completed`, `failed`, `cancelled`, or `skipped`.
Duration covers command execution and artifact selection/reading/parsing, excluding
test staging; existing scoring deadlines still apply. Failures before verifier entry
(e.g. staging) have normal framework errors but no verifier record. A hard process
death can lose the episode and its metadata; at-least-once persistence still applies.
Output tails may contain sensitive task content; treat them like trajectory logs.

V2 non-submission preserves its zero reward and records `skipped/not_submitted`.
The collection view exposes provenance as `cell.assessment.verifier`, aggregates it
as `task.verification_statuses`, and provides `task.durations("verifier")` samples.
Older/absent provenance is `unknown`, never inferred as completed. Skips produce a
`VerifierSkipped` diagnostic while remaining scored training penalties.

This validates the artifact contract, not the correctness of verifier logic. A
verifier that writes the wrong finite score still needs oracle/reference-solution
testing to uncover that defect. Existing collections are not rewritten: start a
new collection with updated evaluator/code provenance for the changed scoring policy.

Tests cover parsing, both tasksets' actual scoring hooks, error propagation, valid
nonzero-exit verdicts, v2 skipping, and cancellation. The opt-in oracle suite also
runs a deliberately broken verifier alongside a healthy task through EnvServer and
EnvClient, asserting a failed episode with no score and an unaffected successful peer.

## Persistence and resumption

`open_store` owns one collection's writer lock. `run_pending` sends only requests
without published results to the executor and saves each outcome before yielding it:

```python
from terminal_agents_rl.persistent_rollouts import run_pending
from terminal_agents_rl.rollout_records import CollectionManifest
from terminal_agents_rl.rollout_store import open_store
from terminal_agents_rl.verifiers_rollouts import verifiers_codec

manifest = CollectionManifest(
    settings={
        "model_revision": model_revision,
        "environment": resolved_env_config,
        "sampling": resolved_sampling,
        "code_revision": code_revision,
    }
)
# collection_dir must be on the verified global shared workspace mount.
try:
    with open_store(collection_dir, manifest, verifiers_codec()) as store:
        store.add_requests(requests)
        async with run_pending(store, VerifiersRunner(env_client), concurrency=24) as results:
            async for result in results:
                report_progress(result)  # already saved when delivered
finally:
    await env_client.close()
```

Reopen with the same manifest to resume. Callers must pin and accurately record the
model/checkpoint, task contents, harness, sampling, and code that execute the work.
The manifest is an equality guard, not automatic provenance discovery or validation
of what an external server actually serves. Do not put resolved credentials in it.
Concurrency can change between invocations without changing collection identity.

Each collection contains:

```text
manifest.json
.writer.lock
requests/<sha256-of-request-id>.json
results/<sha256-of-request-id>.json
```

The original ID is preserved inside every record. Names such as `task-a/7` cannot
escape the collection directory. `RolloutRequest.metadata` optionally records task
name, repeat index, or `retry_of`; the executor and store do not interpret these.
Add repeats by adding requests with new IDs. Adding the same request again is safe;
changing an existing ID's inputs, timeout, or metadata is rejected. Conflicting
entries are checked before publishing a new batch, although a crash during batch
publication may leave a partial batch: resubmit the same plan to finish recording it.

`Returned` persists the episode exactly as supplied, including verifier failures.
`Failed` persists an exception that prevented an episode from returning. Both are
terminal outcomes and remove the request from pending work. Explicit retries use
new IDs, optionally recording the original ID as `retry_of`. Existing results are
immutable: identical saves are idempotent, different saves raise `RecordConflict`.

Publication writes a mode-0600 temporary file beside the destination, flushes and
fsyncs it, then atomically installs the final name without overwriting an existing
record and fsyncs the directory. This uses a hard link between two files on the same
persistent filesystem, followed by removal of the temporary name; no symlinks are
used. Readers ignore leftover `.tmp` files. These may be left by a killed writer.
Malformed published records fail when read rather than silently becoming rewards.

Resume uses final filenames as completion receipts; it does not load every episode
just to find missing work. `iter_results()` validates and streams the saved results
for consuming code. Order is unspecified with respect to task or repeat coordinates.
The store assumes published files are not externally edited, deleted, or corrupted.
It is not a backup system or an integrity scan on every resume.

An OS-managed advisory lock rejects another writer with `CollectionBusy` and releases
on process exit. Never delete the lock file to unlock a collection: that can admit
two writers on different inodes. Filesystem lock recovery after machine failure is
subject to NFS server/client recovery. The implementation requires POSIX locking,
hard links, and directory fsync; unsupported filesystems fail rather than silently
weakening durability. Current tests exercise these operations on the shared NFS
mount, including writer exclusion and abrupt process exit on one host.

Cancellation waits for an already-started file publication before releasing the
writer lock. File writes run off the event loop. A process can still die after a
rollout finishes but before its result is published: that request runs again on
resume. This is **at-least-once execution**, with one immutable saved result per ID.
An early exit can also discard completed but unconsumed executor results; they remain
pending. Keep the store open until the `run_pending` context has exited.

The file store is backend-independent: supply a `RolloutCodec` with Pydantic
`TypeAdapter`s for your request and result payload types. `verifiers_codec()` supplies
the concrete adapters for `VerifiersInput` and `WireEpisode`; construct it after
registering the taskset/runtime plugins.

`uv run pytest tests/test_rollout_store.py` exercises conflict checks, at-least-once
reexecution, failure retention, interrupted publication, cancellation during writes,
and writer exclusion/recovery in separate processes. The opt-in oracle test below
also closes and reopens the collection across actual server restarts, then extends
the repeat count while checking that earlier results are byte-for-byte unchanged.

## Executor without persistence

```python
from terminal_agents_rl.rollout_execution import execute
from terminal_agents_rl.rollouts import RolloutRequest
from terminal_agents_rl.verifiers_rollouts import VerifiersInput, VerifiersRunner

# env_client is connected to an already started verifiers environment server.
inputs = VerifiersInput(
    task_data=task.data.model_dump(mode="json"),
    model=model_name,
    client=client_config,
    sampling=sampling_config,
)
requests = [RolloutRequest(f"task-a/{i}", inputs, timeout_sec=1200) for i in (4, 7)]
try:
    async with execute(requests, VerifiersRunner(env_client), concurrency=2) as results:
        async for result in results:
            await save_result(result)
finally:
    await env_client.close()
```

Results arrive as completed work becomes available; simultaneous completions have
unspecified order. Admission and buffered results are bounded by concurrency. The
input sequence is snapshotted and IDs validated before execution. Do not mutate
payloads or shared configuration while work is running.

`Returned.value` is the original episode, including unsuccessful episodes and their
errors. `Failed` means the callable raised without returning an episode. It records
exception type, message, traceback, elapsed time, and whether the executor's deadline
expired. Callers should treat exception details as potentially sensitive, just as
they treat underlying task logs. Logs from the executor itself contain IDs, timings,
and exception types, not payloads or credentials.

Deadlines exclude queue time. They use cooperative async cancellation, not a hard
process kill. A backend that suppresses cancellation can delay shutdown. External
cancellation propagates, and context exit cancels and joins remaining calls. Verifiers
sends a best-effort cancellation message to the server; client shutdown drains these
messages but does not prove remote sandbox cleanup has finished. Close the client
after exiting the executor. No result is manufactured for cancelled requests.

Use one consumer per result iterator and consume it only inside its context. On
early exit, unconsumed results are not persisted by this layer. On restart the caller
can resubmit IDs lacking saved results; this is not an exactly-once execution promise.

Validation:

- `uv run pytest tests/test_rollout_execution.py` tests the backend-independent contract.
- `just check-verifiers` includes the real EnvClient transport/serialization test
  against a controlled local responder. It needs neither inference nor a sandbox.
- `uvx ty check --python "$PRIME_RL_VENV/bin/python" src/terminal_agents_rl/rollouts.py src/terminal_agents_rl/rollout_execution.py src/terminal_agents_rl/verifiers_rollouts.py tests/test_rollout_execution.py tests/test_verifiers_rollouts.py`

The transport test is not an oracle sandbox test. For real sandbox validation,
select harness `tarl-oracle` with the `tarl-terminal` or `tarl-vanillux-v2` taskset.
When constructing environment configs directly in Python, call
`terminal_agents_rl.verifiers_runtime.register()` before validating a config that
names the `local-broker` runtime.
The harness stages the task's complete `solution/` directory at `/solution` and runs
`bash /solution/solve.sh` in the task's working directory. It requires `tar`, `bash`,
and GNU `timeout` in the image. `timeout_sec` defaults to 120 seconds, with a five
second kill grace. The normal task verifier supplies the reward. Missing solutions
and nonzero exits become harness errors. Successful reference execution marks
submission for the v2 taskset; this is oracle execution, not a policy trajectory.
No model calls or synthetic assistant turns are produced.

The opt-in integration test runs two bundled trivial tasks twice through a real
`EnvServer`, `EnvClient`, broker runtime, and verifier, checking distinct episode and
runtime identities and saving episodes with their request IDs. Run `just doctor`
first and verify `workspace` is the global shared mount with `findmnt -T workspace`.
This test needs no GPU; a doctor failure solely from all GPUs being busy does not
prevent running it. Use a fresh output directory on every invocation:

```bash
mkdir -p workspace/oracle-tests
oracle_output=$(mktemp -d "$PWD/workspace/oracle-tests/run-XXXXXX")
TARL_ORACLE_OUTPUT="$oracle_output" UV_PROJECT_ENVIRONMENT="$PRIME_RL_VENV" \
    uv run --no-sync --with pytest-spec --project third_party/prime-rl \
    pytest tests/test_verifiers_oracle.py -p no:randomly
```

The integration test is skipped unless `TARL_ORACLE_OUTPUT` is set. Outputs must
be inside this checkout's shared workspace mount and cannot use symlink paths.
It connects inference settings to a closed local port, so any accidental model
request fails instead of silently requiring a serving process.
