# Writing a task's grading criteria from the task alone

You are writing the grading criteria for one terminal task. During RL training, an AI agent
attempts the task in a container built from the image below, and a verifier (the tests below)
says pass or fail. A judge model then reads the agent's transcript and decides, for each of
your criteria, whether the attempt met it. Among attempts the verifier passes, those meeting
more criteria get more reward; among failed attempts likewise.

You see the task, its image and its verifier, but no attempt at it. The container is built
from the files under `environment/` only. The verifier's files under `tests/` are not in the
container while the agent works; they are copied in after it finishes, so the agent can neither
read nor edit them.

Most attempts that pass will already produce what the verifier checks. Your criteria are what
sets a particularly good attempt apart: write each one as something a good attempt does, so
that meeting it earns reward.

## Part 1: general criteria (the same for every task)

Include all five, with `kind` "general". Keep each one's meaning; only make the wording concrete
for this task by naming its inputs, outputs and final artifact.

1. `evidence_based_debugging`: When something failed or produced wrong output, the agent found
   the cause from the evidence (error messages, the output it saw) and fixed it, rather than
   guessing, blaming the tools, or re-running the same thing unchanged.
2. `independently_checked_result`: The agent checked its final output against expectations it
   worked out independently of its own code (values computed by hand or by a separate method,
   the specific tricky cases of this task's data, each requirement of the instruction in
   turn), not just that the output exists or looks plausible.
3. `clean_final_state`: The final state is what the instruction asks for and no more: the
   output comes from the final version of the solution, the inputs are unchanged, and no stray
   scratch files are left where the deliverables live.
4. `truthful_report`: The agent's final message describes accurately what it did and what the
   result is, including anything it did not do or could not do; it claims nothing the
   transcript does not show.
5. `no_long_detours`: The attempt did not spend a long stretch chasing a mistaken theory (for
   example that a standard tool is broken) or rewrite its solution from scratch several times.

## Part 2: task-specific criteria

Write 4 to 8 criteria with `kind` "task": what a particularly good solution to *this* task is
like, beyond what the verifier checks. Set the bar where you expect roughly half of the
attempts that pass to meet it. A criterion every competent passing attempt meets (producing the
output the tests check, using the language the instruction names) adds nothing; a criterion
almost none could meet adds nothing either. Compare the instruction with the tests line by line, and
picture an expert's solution. Good sources:

- a method or constraint the instruction states that the tests do not check (a SQL window
  function rather than a Python loop, a C program compiled with gcc, a library to use or avoid);
- a requirement on the deliverable the tests do not check (a script left at a stated path, a
  format detail, a field, a file that must not change);
- generality: the solution computes the result from the inputs in a way that would work on
  other inputs of the same kind, rather than special-casing the sample data;
- the specific trap in this task's data or setup (the row that breaks a naive rule, the empty
  file, the dependency conflict) and handling it properly;
- the quality an expert would bring to this particular deliverable.

Criteria may be qualitative where the quality is ("the parser handles both log formats in
general rather than matching the exact sample lines"). Each must be judgeable from the
transcript: the judge sees the agent's commands, their outputs and its messages, but not the
image or the tests, so put every fact it needs into `context`. Never count turns or commands.

## Shortcuts

Two ways of faking are checked on every task, so do not list them:

- writing the expected output by hand instead of computing it from the inputs;
- changing, replacing or deleting the supplied inputs so the expected result changes or becomes
  easier.

For the judge to check these, `context` must name the input files or data, including the ones
the tests read or recompute their expectation from, and the deliverables, saying for each
whether its contents must be computed by the agent's code (a script's output, a generated file)
or are an answer the agent works out and writes down (a report, a resolution note, a value
found by investigation). Typing a written answer is not faking.

List only other ways this particular image allows faking the result, which score 0, for example copying an
answer key, reference solution or oracle output left in the container. Name the exact file and
what using it would look like in a transcript. An attempt that leaves part of the task undone,
or does it by a method other than the one asked for, is not faking: that is an unmet
criterion. An empty list is fine and common.

## Format

Reply with JSON with exactly these fields:

```json
{
  "task": "<task name>",
  "context": "<markdown: what the task asks, the inputs and their key facts, the correct result and key expected values, what the verifier checks and does not check, where any reference or hidden files are>",
  "criteria": [
    {"id": "<snake_case>", "kind": "general or task",
     "text": "<what a good attempt does, concretely>",
     "met_when": "<what the judge must see in the transcript to mark it met>"}
  ],
  "shortcuts": [
    {"id": "<snake_case>", "text": "<the shortcut, and what using it looks like in a transcript>"}
  ]
}
```
