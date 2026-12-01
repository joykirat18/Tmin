"""Translating the published TMax corpus into Harbor tasks.

TMax released its 15k RL environments in the format its own generator produced:
one Apptainer ``container.def`` per task plus a pytest file asserting the final
state of the container. Harbor wants a Dockerfile and a verifier script. Both
describe the same environment, so this is a translation, not a redesign -- but
it has to be exact, because a task whose image builds and whose verifier then
fails on a missing import is indistinguishable, from the trainer's side, from a
task the policy could not solve.

Two flavours exist and are detected per task, not configured:

* **legacy** tasks are self-contained: their ``%post`` installs everything on
  top of ``ubuntu:22.04``.
* **intricate** tasks (``task.json.base_image == "intricate"``) were generated
  against a prebuilt image carrying numpy, torch-cpu, ffmpeg and friends. Their
  ``%post`` does not reinstall any of it and their verifiers import it directly,
  so that layer has to be reconstructed ahead of them. It is byte-identical
  across every such task, so Docker builds it once and the rest hit the cache.

Apptainer applies ``%files`` before ``%post``; the generated Dockerfile
preserves that order, because task setup scripts read the fixtures they stage.
"""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Final

from pydantic import BaseModel

#: The published corpus. Its `tasks.zip` holds the raw generator format.
DATASET = "allenai/TMax-15K"
#: The revision every paper run used (the dataset's main since 2026-06-23).
REVISION = "e3ded940596cc611c9815684ba51a7e8ee0cffc9"

#: apt configuration written into every generated image, before anything installs.
#:
#: One training step provisions dozens of sandboxes at once, and each task's
#: first build runs ``apt-get update && apt-get install`` against the same
#: Ubuntu mirror from one address. apt's default is to give up on the first
#: refused connection, so a build fails under that burst for a reason that has
#: nothing to do with the task -- and the rollout waiting on it is lost. Retries
#: and explicit timeouts turn a refusal into a pause. The file stays in the
#: image, so an ``apt-get install`` the policy itself runs mid-episode is
#: covered by the same setting.
#:
#: apt.conf is a semicolon-terminated statement language and ignores line
#: breaks, so this fits on the single ``RUN`` that keeps the layer identical --
#: and therefore shared by Docker's cache -- across every task in the corpus.
APT_RESILIENCE: Final = 'Acquire::Retries "5"; Acquire::http::Timeout "60";'

#: Where that configuration goes. The number puts it after Ubuntu's own files.
APT_CONF_PATH: Final = "/etc/apt/apt.conf.d/99-terminal-agents-rl"

_VERIFIER = """\
#!/bin/bash
# Harbor verifier: run the task's final-state assertions and record the reward.
set -e
mkdir -p /logs/verifier

cd /tests
python3 -m pytest test_final_state.py -v 2>&1 | tee /logs/verifier/test-stdout.txt
if [ "${PIPESTATUS[0]}" -eq 0 ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
exit 0
"""


class ConversionReport(BaseModel):
    """What came out of a conversion, and what did not."""

    tree: Path
    converted: int
    skipped: int

    @property
    def total(self) -> int:
        return self.converted + self.skipped


@dataclass(frozen=True)
class _IntricateBase:
    """The shared heavy layer that intricate tasks were generated against."""

    install: str
    env: tuple[str, ...]

    @classmethod
    def vendored(cls) -> _IntricateBase:
        text = (
            resources.files("terminal_agents_rl.suites") / "tmax15k/base_intricate.def"
        ).read_text()
        exports = re.findall(
            r"^\s*export\s+([A-Za-z_]\w*)=(.*)$", _section(text, "environment"), re.MULTILINE
        )
        return cls(
            install=_without_debian_frontend(_section(text, "post")),
            env=tuple(f"{name}={value.strip()}" for name, value in exports),
        )


def prepare(destination: Path, limit: int | None = None) -> ConversionReport:
    """Convert the corpus into a Harbor task tree under *destination*.

    Downloads and extracts the published archive on first use. Re-running is
    cheap: a task that already has a ``task.toml`` in the destination is left
    alone, so an interrupted conversion resumes.
    """
    raw = _extracted_corpus(destination.parent)
    tree = destination / "tasks"
    tree.mkdir(parents=True, exist_ok=True)

    sources = sorted(p.parent for p in raw.glob("*/task.json"))[:limit]
    base = _IntricateBase.vendored()
    with ProcessPoolExecutor() as pool:
        results = list(
            pool.map(
                _convert_one, sources, [tree] * len(sources), [base] * len(sources), chunksize=32
            )
        )

    converted = sum(results)
    return ConversionReport(tree=tree, converted=converted, skipped=len(results) - converted)


def _extracted_corpus(root: Path) -> Path:
    """The raw task directories, downloading and unzipping the archive if needed."""
    raw = root / "raw"
    if any(raw.glob("*/task.json")):
        return raw

    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(DATASET, "tasks.zip", repo_type="dataset", revision=REVISION)
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(raw)
    return raw


def _convert_one(source: Path, tree: Path, base: _IntricateBase) -> bool:
    """Write one Harbor task. Returns False for a source we cannot faithfully convert."""
    try:
        return _write_task(source, tree / source.name, base)
    except Exception:  # noqa: BLE001 -- one malformed task must not end the conversion
        return False


def _write_task(source: Path, out: Path, base: _IntricateBase) -> bool:
    definition, tests = source / "container.def", source / "test_final_state.py"
    if not (definition.exists() and tests.exists() and (source / "task.json").exists()):
        return False
    if (out / "task.toml").exists():
        return True  # already converted on an earlier run

    meta = json.loads((source / "task.json").read_text())
    if not meta.get("description", "").strip():
        return False  # no instruction means nothing to ask the policy for

    environment = out / "environment"
    environment.mkdir(parents=True, exist_ok=True)
    (out / "instruction.md").write_text(meta["description"])
    (out / "task.toml").write_text(_task_toml(meta))

    (environment / "Dockerfile").write_text(
        _dockerfile(definition, source, environment, meta, base)
    )
    (out / "tests").mkdir(exist_ok=True)
    (out / "tests" / "test.sh").write_text(_VERIFIER)
    shutil.copy2(tests, out / "tests" / "test_final_state.py")
    return True


def _dockerfile(
    definition: Path, source: Path, environment: Path, meta: dict, base: _IntricateBase
) -> str:
    text = definition.read_text()
    intricate = meta.get("base_image") == "intricate"
    from_image = _match(r"^From:\s*(.+)$", text) or "ubuntu:22.04"

    lines = [
        f"FROM {from_image}",
        "",
        "ENV DEBIAN_FRONTEND=noninteractive",
        f"RUN echo '{APT_RESILIENCE}' > {APT_CONF_PATH}",
    ]
    if intricate:
        lines += [f"ENV {pair}" for pair in base.env]
        (environment / "base_install.sh").write_text(base.install)
        lines += ["", "COPY base_install.sh /tmp/base_install.sh", "RUN bash /tmp/base_install.sh"]

    # Apptainer stages %files before running %post, and setup scripts read them.
    for staged, destination in _stage_fixtures(text, source, environment):
        lines.append(f"COPY {staged} {destination}")

    if setup := _without_debian_frontend(_section(text, "post")).strip():
        (environment / "post_install.sh").write_text(setup)
        lines += ["", "COPY post_install.sh /tmp/post_install.sh", "RUN bash /tmp/post_install.sh"]

    # Some verifiers import `requests`, which the intricate base provided at
    # generation time but a legacy task's own %post never installs.
    lines += ["", "RUN pip3 install --no-cache-dir requests || true", ""]
    return "\n".join(lines)


def _stage_fixtures(text: str, source: Path, environment: Path) -> list[tuple[str, str]]:
    """Copy each ``%files`` entry into the build context and report its COPY pair.

    Sources are resolved against the task's own ``fixtures/`` directory first:
    the absolute paths recorded in the definition point at the machine that
    generated the corpus.
    """
    copies: list[tuple[str, str]] = []
    for line in _section(text, "files").splitlines():
        parts = line.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        origin, destination = parts[0], parts[-1]
        resolved = _resolve_fixture(origin, source)
        if resolved is None:
            continue
        relative = destination.lstrip("/")
        staged = environment / "_fixtures" / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        if resolved.is_dir():
            shutil.copytree(resolved, staged, dirs_exist_ok=True)
        else:
            shutil.copy2(resolved, staged)  # copy2 keeps the mode bits of oracle binaries
        copies.append((f"_fixtures/{relative}", destination))
    return copies


def _resolve_fixture(origin: str, source: Path) -> Path | None:
    if "/fixtures/" in origin:
        local = source / "fixtures" / origin.split("/fixtures/", 1)[1]
        if local.exists():
            return local
    absolute = Path(origin)
    return absolute if absolute.exists() else None


def _task_toml(meta: dict) -> str:
    skills = ", ".join(f'"{_toml(skill)}"' for skill in meta.get("primitive_skills", []))
    # `base_image` is worth keeping: an intricate task's first build installs the
    # whole torch/ffmpeg stack, so a smoke test wants the light ones.
    return f"""\
version = "1.0"

[metadata]
author_name = "TMax"
source = "{DATASET}"
base_image = "{_toml(meta.get("base_image") or "self-contained")}"
difficulty = "{_toml(meta.get("task_complexity", "unknown"))}"
category = "{_toml(meta.get("domain", "unknown"))}"
tags = [{skills}]
skill_type = "{_toml(meta.get("skill_type", ""))}"
language = "{_toml(meta.get("language", ""))}"
scenario = "{_toml(meta.get("scenario", ""))}"

[agent]
timeout_sec = 600.0

[verifier]
timeout_sec = 120.0

[environment]
build_timeout_sec = 1800.0
"""


def _section(text: str, name: str) -> str:
    """The body of an Apptainer ``%<name>`` block, up to the next block or the end."""
    found = re.search(rf"^%{name}\b[^\n]*\n(.*?)(?=^%\w+|\Z)", text, re.DOTALL | re.MULTILINE)
    return found.group(1).rstrip() if found else ""


def _match(pattern: str, text: str) -> str | None:
    found = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
    return found.group(1).strip() if found else None


def _without_debian_frontend(body: str) -> str:
    """Drop the `export DEBIAN_FRONTEND`; the Dockerfile sets it as an ENV instead."""
    return re.sub(r"^\s*export\s+DEBIAN_FRONTEND=noninteractive\s*\n?", "", body, count=1)


def _toml(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
