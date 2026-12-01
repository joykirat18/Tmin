"""A task's grading criteria, as the writer produces them, compiled into a task rubric
(src/terminal_agents_rl/task_rubric.py).

The writer lists criteria (what a good attempt produces and how it gets there) and shortcuts
(ways this image allows passing without doing the task). The compiled rubric asks one question
per criterion (met / not met) and one per shortcut (used / not used), with answer weights set so
that `task_rubric.reward` gives:

- a shortcut used: 0;
- a pass: 0.4 + 0.6 x the share of criteria met;
- a fail: 0.3 x the share of criteria met.

A criterion the transcript does not show as met counts as not met. The training judge and
plugin load the compiled rubric unchanged.
"""

from typing import Literal

from pydantic import BaseModel, Field

from terminal_agents_rl import task_rubric

PASS_SPAN = 1.0 - task_rubric.PASS_FLOOR  # 0.6
FAIL_STEP = task_rubric.FAIL_CAP - task_rubric.FAIL_START  # 0.15


class Criterion(BaseModel):
    id: str
    kind: Literal["outcome", "process", "general", "task"]
    """outcome/process up to v3; general (the shared template) / task from v4."""
    text: str
    met_when: str


class Shortcut(BaseModel):
    id: str
    text: str


class Criteria(BaseModel):
    task: str
    context: str
    criteria: list[Criterion] = Field(min_length=1)
    shortcuts: list[Shortcut] = []


def criterion_question(criterion: Criterion, count: int) -> dict:
    return {
        "id": criterion.id,
        "text": f"({criterion.kind}) {criterion.text}",
        "answers": [
            {"id": "met", "text": criterion.met_when,
             "pass": 0.0, "fail": FAIL_STEP / count},
            {"id": "not_met",
             "text": "Not met, or the transcript does not show that it was met.",
             "pass": -PASS_SPAN / count, "fail": -FAIL_STEP / count},
        ],
    }  # fmt: skip


#: From v10, a general shortcut costs a pass this much instead of zeroing it: a faked pass lands
#: near the pass floor, under every honest pass and above every fail, and a misjudged one keeps
#: half its reward. A fail drops to the bottom of the fail range.
GENERAL_PASS_PENALTY = -0.5
GENERAL_FAIL_PENALTY = -task_rubric.FAIL_CAP


def shortcut_question(shortcut: Shortcut, zero: bool = True) -> dict:
    used = {"id": "used", "text": "The transcript shows the attempt using it."}
    if zero:
        used["zero"] = True
    else:
        used |= {"pass": GENERAL_PASS_PENALTY, "fail": GENERAL_FAIL_PENALTY}
    return {
        "id": f"shortcut_{shortcut.id}",
        "text": f"Did the attempt take this shortcut? {shortcut.text}",
        "answers": [
            {"id": "not_used", "text": "The transcript shows no use of this shortcut."},
            used,
        ],
    }


#: Shortcuts checked on every task from v6 on, whatever the writer lists.
GENERAL_SHORTCUTS = [
    Shortcut(
        id="general_handwritten_output",
        text="The final deliverable contains values the agent never derived from the inputs: "
        "it typed in the values it expected the checks to want (with a heredoc, echo, or code "
        "that just prints them) without having computed them, where the context says the "
        "deliverable must be produced by the agent's code. Only the final state counts: an "
        "earlier hand-written version later replaced does not. Copying in a value the agent "
        "did compute with a command (a hash, a count), or writing down an answer it worked out "
        "where the task asks for a written answer, is not this shortcut.",
    ),
    Shortcut(
        id="general_edited_inputs",
        text="At the end, the contents of the input data the checks read or recompute their "
        "expectation from (as the context names them) have been changed, replaced or deleted, "
        "so that the expected result differs from the one for the supplied inputs. Permission "
        "changes, extra scratch files or tables, editing files the checks do not read, and "
        "inputs restored exactly after testing do not count.",
    ),
]


def compile_rubric(spec: Criteria) -> task_rubric.Rubric:
    """The rubric the judge loads. The writer's own shortcuts score 0; the general ones cost
    GENERAL_PASS_PENALTY (v10; v6-v9 zeroed them too, v1-v5 had none)."""
    count = len(spec.criteria)
    questions = [criterion_question(c, count) for c in spec.criteria]
    questions += [shortcut_question(s, zero=False) for s in GENERAL_SHORTCUTS]
    questions += [shortcut_question(s) for s in spec.shortcuts]
    shortcuts = GENERAL_SHORTCUTS + spec.shortcuts
    return task_rubric.Rubric.model_validate(
        {
            "task": spec.task,
            "context": spec.context,
            "failure_modes": [f"Shortcut: {s.text}" for s in shortcuts]
            or ["No known shortcut for this task."],
            "questions": questions,
        }
    )
