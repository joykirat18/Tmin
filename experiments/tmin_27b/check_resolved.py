"""Parse a dry run's resolved subconfigs the way the launched processes will.

    python check_resolved.py RESOLVED_DIR

`rl --dry-run` validates the combined config, but each process re-parses its own resolved file
(`orchestrator @ resolved/orchestrator.json`, ...), where every default is written out as if set.
The first 27B launch passed the dry run and died on that re-parse (an explicit preserve_thinking
default contradicting thinking_retention). This runs the same `cli()` parse for each file.
"""

from __future__ import annotations

import sys
from pathlib import Path

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.config import cli

CLASSES = {
    "orchestrator.json": OrchestratorConfig,
    "trainer.json": TrainerConfig,
    "inference.json": InferenceConfig,
}


def main() -> None:
    resolved = Path(sys.argv[1])
    for name, cls in CLASSES.items():
        sys.argv = [name, "@", str(resolved / name)]
        cli(cls)
        print(f"{name}: parses")


if __name__ == "__main__":
    main()
