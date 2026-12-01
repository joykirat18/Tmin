"""This project's tasks and agent, as a verifiers plugin.

verifiers finds a taskset or a harness by importing a module named after the id
it was given and taking the one subclass that module exports through
``__all__``. That is the supported way to add either, so it is how this package
is offered to prime-rl:

    --env.taskset.id tarl-terminal --env.agent.harness.id tarl-terminal

Both come from here. The taskset is Harbor tasks with their Dockerfile
environments built through the sandbox broker; the harness is TMax's vanillux
loop. They travel together because they are two halves of one agreement -- the
tasks assume a stateful shell and a submit marker, and the harness provides
exactly those.

The runtime cannot be offered the same way: verifiers picks one by matching a
discriminated union on a ``type`` field rather than by importing a module, so
:func:`terminal_agents_rl.verifiers_runtime.register` still has to widen that
union. Registering it here means a run naming this plugin gets the broker
runtime available without having to know that.
"""

from terminal_agents_rl import verifiers_harness, verifiers_runtime, verifiers_taskset

# Widening the runtime union has to happen before a config mentioning
# `local-broker` is parsed, and importing this module is the earliest point at
# which we know a run intends to use any of it.
verifiers_runtime.register()

BrokerHarborTaskset = verifiers_taskset.taskset_class()
VanilluxHarness = verifiers_harness.harness_class()

__all__ = ["BrokerHarborTaskset", "VanilluxHarness"]
