"""Write one file per task holding what a rubric writer sees: the task, its verifier, its image.

    uv run python experiments/task_rubrics/bundle.py task_a task_b ...

The source is the Harbor form of the task, which is what the sandbox builds and grades:
`instruction.md` (what the agent is told), every file under `environment/` (the Dockerfile,
its install scripts and the staged fixtures) and every file under `tests/` (the verifier). Text
files are included whole up to TEXT_CHARS; longer ones keep their head and tail. Binary files are
listed by path and size only. No rollout of the task is included.
Writes workspace/experiments/task_rubrics/bundles/<task>.md.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "workspace/experiments" / HERE.name
TASKS = ROOT / "workspace/corpora/tmax15k/harbor-all/tasks"
TEXT_CHARS = 20_000


def text_of(path: Path) -> str | None:
    """The file's text, or None for a binary file."""
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(text) <= TEXT_CHARS:
        return text
    half = TEXT_CHARS // 2
    cut = len(text) - TEXT_CHARS
    return f"{text[:half]}\n[... {cut:,} characters cut ...]\n{text[-half:]}"


def render_file(path: Path, root: Path) -> str:
    name = path.relative_to(root).as_posix()
    text = text_of(path)
    if text is None:
        return f"### `{name}` (binary, {path.stat().st_size:,} bytes, not shown)"
    return f"### `{name}`\n\n````\n{text.rstrip()}\n````"


def section(title: str, folder: Path) -> list[str]:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    return [f"## {title}", *(render_file(p, folder.parent) for p in files)]


def bundle(task: str) -> Path:
    folder = TASKS / task
    parts = [
        f"# {task}",
        "## Instruction the agent sees (`instruction.md`)",
        (folder / "instruction.md").read_text().strip(),
        *section(
            "The image: files that build the agent's container (`environment/`)",
            folder / "environment",
        ),
        *section("The verifier: files run after the agent finishes (`tests/`)", folder / "tests"),
    ]
    path = OUT / "bundles" / f"{task}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n")
    return path


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = bundle(name)
        print(f"{path}: {len(path.read_text()) // 4:,} tokens (approx)")
