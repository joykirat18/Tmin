"""Widen prime-rl's task-sampler union before any config schema is compiled.

Prime-RL's ``CurriculumConfig.sampler`` is a Pydantic discriminated union that
is baked into ``RLConfig``'s core schema the moment ``prime_rl.configs`` is
imported. A plugin cannot widen it from inside config validation, because by
then the schema that would have to change is the one doing the validating --
the tag is rejected before our taskset module is ever reached.

Nor is one process enough: ``rl`` launches the trainer, the orchestrator and an
env server per source as separate processes, and each parses the same config.

``sitecustomize`` is the supported hook that runs before any of that, in every
one of those processes, because they all inherit ``PYTHONPATH``. It is put on
the path by this experiment's ``run.sh`` for the length of the run and is not
installed into the environment, so nothing outside this run is affected.

Two rules hold here, both learned the hard way. Nothing may be written to
stdout: the launcher runs a helper interpreter whose stdout it parses for the
run's shape, and a stray line there is read as a config value. And a missing
``prime_rl`` is not an error: that same helper runs in the outer project
environment, which has no prime-rl in it and needs none.
"""

import os
import sys

if os.environ.get("TARL_REGISTER_STREAMING_POOL") == "1":
    try:
        import prime_rl  # noqa: F401 -- absent in the outer environment, which is fine
    except ModuleNotFoundError:
        pass
    else:
        try:
            from terminal_agents_rl import curriculum_pool

            curriculum_pool.register()
        except Exception as error:  # noqa: BLE001 -- never break interpreter startup
            # Reported, not raised: a traceback out of site initialisation takes
            # down every process in the run and names none of them. Letting the
            # config parse fail on the unknown tag points at the real problem.
            print(
                f"sitecustomize: streaming-pool registration failed: {error!r}",
                file=sys.stderr,
            )
