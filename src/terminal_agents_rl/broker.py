"""Harbor sandboxes served by the local ``docker-sandbox-broker``.

We train inside a container that deliberately has no Docker socket, so Harbor
cannot start task sandboxes the usual way. The sibling broker does it for us
over an authenticated Unix socket and ships a Harbor environment class for it.

Harbor can already load that class -- but only through the ``import_path`` field
of its trial config, and TRL's Harbor integration never sets that field. TRL
passes a *type name*, which Harbor validates against a closed enum of built-in
providers. So the broker is reachable from a Harbor config file and invisible to
everything built on top of Harbor.

:func:`register` closes the gap by making the broker a real Harbor environment
type. After one call, ``environment_type="local-broker"`` works everywhere a
built-in name does -- ``HarborSpec``, the ``harbor`` CLI, our own code -- with no
forks and no per-call-site plumbing.
"""

from __future__ import annotations

import os
import socket
from typing import Final

import httpx
from pydantic import BaseModel

#: Harbor environment type name registered by :func:`register`.
ENVIRONMENT_TYPE: Final = "local-broker"

#: The broker's Harbor environment class. Harbor config files can name this
#: directly; use it wherever Harbor runs somewhere :func:`register` has not run,
#: such as a `harbor` CLI subprocess.
IMPORT_PATH: Final = "docker_sandbox_broker.harbor:LocalBrokerEnvironment"

_ENUM_MEMBER: Final = "LOCAL_BROKER"


class BrokerUnavailableError(RuntimeError):
    """The broker is not configured or not answering."""


class BrokerHealth(BaseModel):
    """What ``GET /health`` reports about the broker we are talking to."""

    status: str
    protocol_version: str
    broker_id: str


def register() -> str:
    """Make the local broker selectable as a Harbor environment type.

    Idempotent. Returns :data:`ENVIRONMENT_TYPE` so callers can write
    ``environment_type=broker.register()`` and keep the dependency visible.
    """
    from harbor.environments import factory
    from harbor.models.environment_type import EnvironmentType

    member = getattr(EnvironmentType, _ENUM_MEMBER, None)
    if member is None:
        member = _extend_enum(EnvironmentType, _ENUM_MEMBER, ENVIRONMENT_TYPE)

    # `_load_environment_class` imports `entry.module` and getattrs `entry.class_name`,
    # which is exactly how `IMPORT_PATH` is spelled -- so the built-in registry can
    # hold the broker without any special case.
    module, class_name = IMPORT_PATH.split(":")
    factory._ENVIRONMENT_REGISTRY[member] = factory._EnvEntry(module, class_name, None)
    return ENVIRONMENT_TYPE


def health(timeout_sec: float = 5.0) -> BrokerHealth:
    """Ask the broker how it is doing.

    Raises :class:`BrokerUnavailableError` when the broker is unconfigured,
    unreachable, or rejecting our token -- the three ways a training run finds
    out too late that nothing can start a sandbox.
    """
    with _client(timeout_sec) as client:
        try:
            response = client.get("/health")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BrokerUnavailableError(f"Broker at {_endpoint()} did not answer: {exc}") from exc
    return BrokerHealth.model_validate(response.json())


def sandboxes() -> list:
    """The sandboxes the broker currently holds for us.

    Empty is the healthy steady state. Anything left here after a run has ended
    is a run that crashed or was killed before it could tear its sandboxes down;
    they hold memory and disk until the broker's own deadline sweep reaches them.
    """
    with sandbox_client() as client:
        return list(client.list())


def release_sandboxes() -> int:
    """Delete every sandbox the broker holds, and report how many. Returns 0 when clean.

    Only safe when nothing is training: this cannot tell a leaked sandbox from
    one a live rollout is in the middle of using.
    """
    with sandbox_client() as client:
        held = list(client.list())
        for sandbox in held:
            client.delete(sandbox.id)
    return len(held)


def sandbox_client():
    """The broker's own client, pointed at wherever the launcher put the socket."""
    from docker_sandbox_broker.client import BrokerClient

    endpoint = _endpoint()
    token = _token()
    if endpoint.startswith("unix://"):
        return BrokerClient(token, uds=endpoint.removeprefix("unix://"))
    return BrokerClient(token, base_url=endpoint)


def _token() -> str:
    if token := os.environ.get("DSB_AUTH_TOKEN"):
        return token
    raise BrokerUnavailableError(
        "DSB_AUTH_TOKEN is not set; the broker rejects unauthenticated calls."
    )


def _endpoint() -> str:
    """Where the broker lives, per the environment the launcher set up."""
    if url := os.environ.get("DSB_URL"):
        return url
    if sock := os.environ.get("DSB_SOCKET"):
        return f"unix://{sock}"
    raise BrokerUnavailableError(
        "Neither DSB_URL nor DSB_SOCKET is set. Start the host broker with "
        "`uv run docker-sandbox-broker-host --allow-docker` and relaunch this "
        "sandbox so the launcher mounts its socket."
    )


def _client(timeout_sec: float) -> httpx.Client:
    endpoint = _endpoint()
    token = os.environ.get("DSB_AUTH_TOKEN")
    if not token:
        raise BrokerUnavailableError(
            "DSB_AUTH_TOKEN is not set; the broker rejects unauthenticated calls."
        )
    headers = {"Authorization": f"Bearer {token}"}
    if endpoint.startswith("unix://"):
        transport = httpx.HTTPTransport(uds=endpoint.removeprefix("unix://"))
        return httpx.Client(
            transport=transport, base_url="http://broker", headers=headers, timeout=timeout_sec
        )
    return httpx.Client(base_url=endpoint, headers=headers, timeout=timeout_sec)


def _extend_enum(enum_cls: type, member_name: str, value: str):
    """Add a member to an already-defined ``str`` Enum.

    Python seals an Enum after class creation, but the lookup tables it consults
    at runtime -- including the one Pydantic uses to validate a field typed as
    this enum -- are ordinary dicts. Writing into them is what "registering a
    plugin into a closed enum" costs; there is no supported alternative short of
    vendoring Harbor's factory.
    """
    member = str.__new__(enum_cls, value)
    member._name_ = member_name
    member._value_ = value
    # Set the class attribute first: EnumType.__setattr__ refuses to touch a name
    # that is already in _member_map_, so registering it there has to come second.
    setattr(enum_cls, member_name, member)
    enum_cls._member_map_[member_name] = member
    enum_cls._value2member_map_[value] = member
    enum_cls._member_names_.append(member_name)
    return member


def unix_socket_available() -> bool:
    """Whether the broker socket exists and accepts a connection (cheap, no HTTP)."""
    sock = os.environ.get("DSB_SOCKET")
    if not sock:
        return bool(os.environ.get("DSB_URL"))
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1.0)
            probe.connect(sock)
    except OSError:
        return False
    return True
