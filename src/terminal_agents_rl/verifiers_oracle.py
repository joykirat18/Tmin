"""Reference solutions for testing the real verifiers sandbox and scoring path."""

import asyncio
import logging
import time
from pathlib import Path

from pydantic import Field
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import Harness
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.tasksets.harbor.taskset import HarborData
from verifiers.v1.trace import Trace

from terminal_agents_rl.task_images import context_tar
from terminal_agents_rl.vanillux_v2_budget import INFO_KEY

logger = logging.getLogger(__name__)


class OracleConfig(HarnessConfig):
    id: str = "tarl-oracle"
    timeout_sec: int = Field(120, ge=1, le=280)


def solution_directory(data: TaskData) -> Path:
    """Resolve only Harbor reference solutions, failing before sandbox execution."""
    if not isinstance(data, HarborData):
        raise HarnessError("oracle requires Harbor task data")
    directory = Path(data.task_dir) / "solution"
    if not (directory / "solve.sh").is_file():
        raise HarnessError(f"no reference solution at {directory / 'solve.sh'}")
    return directory


class OracleHarness(Harness[OracleConfig]):
    """Run trusted reference code in the task sandbox without contacting inference."""

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ProgramResult:
        directory = solution_directory(data)
        started = time.monotonic()
        logger.info("Oracle started task=%s", directory.parent.name)
        archive = await asyncio.to_thread(context_tar, directory)
        await runtime.write("/tmp/tarl-oracle.tar", archive)
        result = await runtime.run(
            [
                "timeout",
                "--kill-after=5s",
                f"{self.config.timeout_sec}s",
                "sh",
                "-c",
                "mkdir -p /solution && tar -xf /tmp/tarl-oracle.tar -C /solution"
                " && bash /solution/solve.sh",
            ],
            {},
        )
        trace.info["oracle"] = {
            "runtime_name": str(getattr(runtime, "name")),
            "elapsed_sec": time.monotonic() - started,
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
        if result.exit_code != 0:
            raise HarnessError(f"reference solution failed (exit {result.exit_code})")
        if getattr(data, "submission_contract", None) == INFO_KEY:
            trace.info[INFO_KEY] = {"submitted": True, "termination_reason": "submitted"}
        logger.info("Oracle finished task=%s", directory.parent.name)
        return result
