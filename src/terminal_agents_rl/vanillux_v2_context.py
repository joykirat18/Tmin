"""Preflight context accounting using the same rendering path as TrainClient."""

import time

from terminal_agents_rl import vanillux


def context_guard(config, trace, ctx, tools=None, warning=None):
    """Preflight accounting for a harness's own tool schemas.

    *tools* are the schemas the harness offers each turn. They must be the ones
    the request actually carries: a count taken against a different tool list
    misreports the prompt by however much the two schemas differ, and this is
    what decides whether an episode is allowed another turn. *warning* replaces
    the text urging submission, for a harness that submits some other way.
    """
    if config.context_window_tokens is None:
        return None
    from verifiers.v1.clients.train import ElasticRendererPool
    from verifiers.v1.errors import HarnessError

    client = trace.agent.config.client
    if getattr(client, "type", None) != "train":
        raise HarnessError("v2 context accounting requires the train client renderer")
    sampling = ctx.sampling.wire_args()
    pool = ElasticRendererPool(
        client.renderer_model_name or ctx.model,
        client.renderer,
        chat_template_kwargs=sampling.get("chat_template_kwargs"),
        multiplex=client.multiplex,
    )

    schemas = [vanillux.BASH_TOOL] if tools is None else tools

    async def count(messages):
        async with pool.acquire() as slot:
            return await slot.run(lambda: rendered_size(slot.renderer, trace, messages, schemas))

    return ContextGuard(config, count, warning)


def rendered_size(renderer, trace, messages, schemas=None, *, use_prefix=True):
    from verifiers.v1.clients.train import _is_valid_incremental_tail, tool_to_wire
    from verifiers.v1.dialects import ChatDialect
    from verifiers.v1.dialects.chat import message_to_wire
    from verifiers.v1.graph import prepare_turn

    if schemas is None:
        schemas = [vanillux.BASH_TOOL]
    request = ChatDialect().parse_request({"messages": messages, "tools": schemas})
    turn = prepare_turn(trace, request.messages)
    tools = [tool_to_wire(t) for t in request.tools]
    tail = [message_to_wire(m) for m in turn.tail]
    previous = (
        turn.previous_token_ids() if use_prefix and _is_valid_incremental_tail(tail) else None
    )
    if previous is not None:
        bridged = renderer.bridge_to_next_turn(*previous, tail, tools=tools)
        if bridged is not None:
            return len(bridged.token_ids)
    rendered = renderer.render(
        [message_to_wire(m) for m in request.messages], tools=tools, add_generation_prompt=True
    )
    return len(rendered.token_ids)


DEFAULT_CONTEXT_WARNING = (
    "Context warning: the conversation is approaching its token limit. "
    "Keep further output brief; submit your current solution before context "
    f"runs out using exactly `echo {vanillux.SUBMIT_MARKER}` in the bash tool. "
    "Without explicit submission your reward is zero."
)

#: The context warning under auto-submission, which grades an unsubmitted episode.
AUTO_SUBMIT_CONTEXT_WARNING = (
    "Context warning: the conversation is approaching its token limit. "
    "Keep further output brief; submit your current solution before context "
    f"runs out using exactly `echo {vanillux.SUBMIT_MARKER}` in the bash tool, "
    "so you choose your stopping point rather than being cut off mid-command."
)


class ContextGuard:
    def __init__(self, config, count, warning=None):
        self.config = config
        self.count = count
        self.warning = DEFAULT_CONTEXT_WARNING if warning is None else warning
        self.warned = False
        self.audit = []

    async def prepare(self, messages):
        started = time.monotonic()
        already_warned = self.warned
        tokens = await self.count(messages)
        tokens, clipped = await self.clip_latest_output(messages, tokens)
        if (
            not self.warned
            and self.config.context_warning_tokens
            and self.config.context_window_tokens - tokens <= self.config.context_warning_tokens
        ):
            self.warn(messages)
            tokens = await self.count(messages)
        remaining = self.config.context_window_tokens - tokens
        record = {
            "prompt_tokens": tokens,
            "remaining_tokens": remaining,
            "clipped": clipped,
            "warning_issued": self.warned and not already_warned,
            "accounting_sec": time.monotonic() - started,
        }
        self.audit.append(record)
        # TrainClient owns sampling and vLLM bounds completion at max_model_len.
        # Do not pretend a harness-side max_tokens overrides the framework.
        return remaining > 0

    def warn(self, messages):
        if self.warned:
            return
        self.warned = True
        messages.append({"role": "user", "content": self.warning})

    async def clip_latest_output(self, messages, tokens):
        # Never rewrite sampled assistant history or earlier tool results. Only
        # bound a new, not-yet-sent observation, retaining its tail (exit status).
        target = self.config.context_window_tokens - self.config.context_response_tokens - 256
        tool = next((m for m in reversed(messages[-2:]) if m["role"] == "tool"), None)
        clipped = False
        while tokens > target and tool and len(tool["content"]) > 256:
            content = tool["content"]
            keep = len(content) // 4
            tool["content"] = (
                content[:keep] + "\n[Output truncated for context budget]\n" + content[-keep:]
            )
            clipped = True
            tokens = await self.count(messages)
        return tokens, clipped
