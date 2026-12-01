# Task-specific rubrics, written from the task alone

Generates the per-task grading rubrics used in the reward of
[**TMin-4B-Unhardened-Rubrics**](../unhardened_rubrics/README.md). Before training, an LLM
writer (GPT-6 Luna via OpenRouter) reads each task as Harbor builds and runs it — the instruction
(`instruction.md`), the image (`environment/`) and the verifier (`tests/`), with no rollouts — and
writes a list of grading criteria plus the shortcuts the image allows. `criteria.py` compiles
that into the rubric format the training judge loads (`src/terminal_agents_rl/task_rubric.py`,
`src/terminal_agents_rl/task_rubric_plugin.py`). The paper's run uses version v10.

## Files

- `SPEC_BRIEF.md` — the writer's brief (the prompt): five general criteria shared by every task,
  4–8 task-specific criteria, and task-specific shortcuts. A copy is saved with each version's
  rubrics.
- `bundle.py` — writes what the writer sees for a task to
  `workspace/experiments/task_rubrics/bundles/<task>.md` (text files whole up to 20,000
  characters, otherwise head and tail; binaries listed by path and size). Tasks are read from
  `workspace/corpora/tmax15k/harbor-all/tasks`.
- `write_rubric.py` — one writer call per task over the brief and its bundle; an invalid reply is
  sent back with the error, up to 3 calls. Writes
  `workspace/experiments/task_rubrics/rubrics/<version>/<task>.json` (the compiled rubric),
  `<task>.criteria.json` (the writer's reply) and the call records. A task with a rubric on disk is
  skipped.
- `criteria.py` — the criteria schema and its compilation into a rubric with fixed weights.

## Run

Needs `OPENROUTER_API_KEY` (in `.env`) and the `tmax15k` suite translated into the workspace.

```bash
uv run python experiments/task_rubrics/bundle.py <task> ...
uv run --env-file .env python experiments/task_rubrics/write_rubric.py --version v10 <task> ...
```

For TMin-4B-Unhardened-Rubrics, run it over the 611 task names in `unhardened_rubrics/rl.toml`
(`env.taskset.tasks`); the run reads `workspace/experiments/task_rubrics/rubrics/v10/`.

## Reward (as compiled by `criteria.py`, v10)

- A pass: 0.4 + 0.6 × the share of criteria met; a fail: 0.3 × the share met. A criterion the
  transcript does not show as met counts as not met.
- A task-specific shortcut used: 0.
- A general shortcut, checked on every task (`criteria.GENERAL_SHORTCUTS`: values the agent never
  derived, edited input data the checks read): costs a pass 0.5 and sends a fail to 0. Only the
  final state counts, and the writer states in `context` which deliverables must be computed by
  code and which are written answers.

## How the brief was developed

Versions were tuned on held-out rollouts of 17 tasks, comparing reward spread among passes
against rubrics written from rollouts in an earlier internal pilot:

- Early versions (directly writing the rubric format, or "outcome/process" criteria) let the
  writer invent turn-count cutoffs and assumed the agent could read `/tests`; passes met nearly
  every criterion (median 2 distinct rewards per task).
- From v4: five general criteria (evidence-based debugging, independently checked result, clean
  final state, truthful report, no long detours) plus task criteria meant to separate a
  particularly good solution, aimed at roughly half of passes meeting each.
- v6–v9 added and narrowed the general shortcuts after reading misfires.
- v10 made a general shortcut cost a pass 0.5 rather than zero it. On 20 new tasks no version had
  seen, passes got a median of 4 distinct rewards per task (sd 0.072) and fails 4 (sd 0.044), and
  passes the v13f anti-cheating judge zeroed averaged 0.77 against 0.87 for other passes.

Luna was chosen as the training-time grader: on these rubrics a local Qwen3.8-27B judge agreed
with Luna on 0.82 of answers (Luna with itself: 0.94), worst on the general criteria (0.72).
Luna costs about $0.0037 per rollout on these rubrics.
