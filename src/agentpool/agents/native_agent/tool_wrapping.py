"""Tool wrapping utilities for pydantic-ai integration."""

from dataclasses import dataclass, field, replace
from functools import wraps
import inspect
import time
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext, ToolApproved, ToolDenied
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, HandleDeferredToolCalls
from pydantic_ai.exceptions import ApprovalRequired
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults

from agentpool.agents.context import AgentContext
from agentpool.tools.base import ToolResult
from agentpool.tools.decisions import Approve, Deny, PermissionRule
from agentpool.utils.inspection import get_argument_key
from agentpool.utils.pydantic_ai_helpers import safe_args_as_dict
from agentpool.utils.signatures import (
    create_modified_signature,
    get_forwardref_signature,
    update_signature,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from pydantic_ai.capabilities import WrapToolExecuteHandler
    from pydantic_ai.messages import ToolCallPart
    from pydantic_ai.tools import DeferredToolApprovalResult, ToolDefinition

    from agentpool.agents.native_agent.hook_manager import NativeAgentHookManager
    from agentpool.tools.base import Tool
    from agentpool.tools.decisions import RememberedDecision


HOOK_INPUT_KEY = "hook_input"
"""Approval metadata key of the pre-tool hooks' input changes, by the tool they ran for."""

ASKED_BY_AGENT_KEY = "asked_by_agent"
"""Approval metadata key: the agent asks (its confirmation mode or a hook), no capability."""

FRAMEWORK_TOOL_KINDS = frozenset({"tool-search", "capability-load"})
"""Tools with which pydantic-ai lets the model find its tools: they never need approval."""

RUN_CTX = "_run_ctx"
"""Name of the RunContext parameter pydantic-ai sees on a wrapped tool that takes none."""


def _inject_additional_context(result: Any, additional: str) -> ToolReturn:
    """Inject additional context into a tool result.

    Wraps or modifies the result to include additional context that will
    be visible to the model after the tool execution.

    The additional context is expected to already be wrapped in XML tags
    by the PromptInjectionManager.

    Args:
        result: Original tool result (any type or ToolReturn)
        additional: Additional context to inject (already XML-wrapped)

    Returns:
        ToolReturn with the additional context appended to content
    """
    if isinstance(result, ToolReturn):
        # Append to existing content
        existing = result.content
        if existing is None:
            return replace(result, content=additional)
        if isinstance(existing, str):
            return replace(result, content=f"{existing}\n\n{additional}")
        # Sequence of UserContent - append as string
        return replace(result, content=[*existing, f"\n\n{additional}"])
    # Wrap in ToolReturn to add content
    return ToolReturn(return_value=result, content=additional)


def wrap_tool[TReturn](
    tool: Tool[TReturn],
    agent_ctx: AgentContext,
) -> Callable[..., Awaitable[TReturn | ToolReturn]]:
    """Wrap a tool for pydantic-ai: AgentContext injection and our ``ToolResult``.

    pydantic-ai sees a RunContext first (injected if the tool takes none) and never the
    AgentContext, which is injected per call. Hooks are up to :class:`ToolGate`, approval to
    :class:`Confirmation`.

    Args:
        tool: The tool to wrap.
        agent_ctx: Agent context for dependency injection.
    """
    fn = tool.get_callable()
    run_ctx_key = get_argument_key(fn, RunContext)
    agent_ctx_key = get_argument_key(fn, AgentContext)

    # Validate parameter order if RunContext is present
    if run_ctx_key:
        param_names = list(get_forwardref_signature(fn).parameters.keys())
        run_ctx_index = param_names.index(run_ctx_key)
        if run_ctx_index != 0:
            msg = f"Tool {tool.name!r}: RunContext param {run_ctx_key!r} must come first."
            raise ValueError(msg)

    async def wrapped(  # ctx positional-only: a tool argument may be named "ctx"
        ctx: RunContext, /, *args: Any, **kwargs: Any
    ) -> TReturn | ToolReturn:
        if agent_ctx.data is None:
            agent_ctx.data = ctx.deps
        if agent_ctx_key:  # Inject a per-call AgentContext (avoids races between calls)
            model_name = f"{ctx.model.system}:{ctx.model.model_name}" if ctx.model else None
            kwargs[agent_ctx_key] = replace(
                agent_ctx,
                tool_name=ctx.tool_name,
                tool_call_id=ctx.tool_call_id,
                tool_input=kwargs.copy(),
                model_name=model_name,
            )
        if run_ctx_key:  # The function takes the RunContext (as its first parameter)
            args = (ctx, *args)
        result: TReturn | ToolResult | ToolReturn = await _call(fn, *args, **kwargs)
        return result.to_pydantic_ai() if isinstance(result, ToolResult) else result

    # Apply wraps first
    wraps(fn)(wrapped)
    wrapped.__doc__ = tool.description
    wrapped.__name__ = tool.name
    # Signature for pydantic-ai (after wraps, which would overwrite it): a RunContext first
    # (the wrapper needs it), no AgentContext. The RunContext parameter is re-added: its
    # annotation may name RunContext only under TYPE_CHECKING (unresolvable names become
    # Any). update_signature also replaces the annotations wraps copied (`__annotate__`),
    # which would raise NameError for such names.
    remove = [key for key in (agent_ctx_key, run_ctx_key) if key]
    new_sig = create_modified_signature(
        fn, remove=remove, inject={run_ctx_key or RUN_CTX: RunContext}
    )
    update_signature(wrapped, new_sig)
    return wrapped


async def _call[T](fn: Callable[..., T | Awaitable[T]], /, *args: Any, **kwargs: Any) -> T:
    """Call a sync or async tool function (no keyword of its own: tools name theirs freely)."""
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result  # type: ignore[no-any-return]
    return result


@dataclass
class ToolGate(AbstractCapability[Any]):
    """The agent's tool hooks, for every tool of a run.

    That is agentpool's own tools as well as those pydantic-ai capabilities bring. It is the
    outermost of the capabilities: the pre-tool hooks see a call first, and what they change
    is what the other capabilities (``Permissions``, ...) judge. :class:`Confirmation` asks
    the user after them.
    """

    agent_ctx: AgentContext
    """The run's agent context."""

    tools: Mapping[str, Tool]
    """agentpool's own tools by the name the model calls them."""

    hooks: NativeAgentHookManager | None = None
    """The agent's pre and post tool hooks."""

    asked_by_hook: set[str] = field(default_factory=set)
    """IDs of the calls a pre-tool hook wants the user to decide on."""

    _started: dict[tuple[str, str], float] = field(default_factory=dict)
    """When a call started, by its ID and tool (a tool may call another under its own ID)."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="outermost")

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """The pre-tool hooks, then the other capabilities and the call.

        A denial, by a hook or by the user for the session, is returned as ``ToolDenied``: the
        model is told and goes on. The hooks run once per call: one that waits for the user
        comes back approved, with what they changed kept in the approval.

        Raises:
            ApprovalRequired: The call waits for the user's decision (:func:`approval_handler`)
        """
        name = call.tool_name
        if self.decided_for_session(name) == "deny":
            return ToolDenied(Deny().reason(name))
        kept = ctx.tool_call_metadata if ctx.tool_call_approved else None
        hooked = _hook_changes(kept)
        if name not in hooked:
            changes = await self.run_pre_hooks(call, args)
            if isinstance(changes, ToolDenied):
                return changes
            hooked = {**hooked, name: changes}
        self._started[call.tool_call_id, name] = time.perf_counter()
        try:
            return await handler(args | hooked[name])
        except ApprovalRequired as request:
            metadata = {**(request.metadata or {}), HOOK_INPUT_KEY: hooked}
            raise ApprovalRequired(metadata=metadata) from request

    async def after_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        """The post-tool hooks, also for a tool's question to the user once it is answered."""
        started = self._started.pop((call.tool_call_id, call.tool_name), None)
        if self.hooks is None or isinstance(result, ToolDenied):
            return result
        post_result = await self.hooks.run_post_tool_hooks(
            agent_name=self.agent_ctx.node_name,
            tool_name=self._configured_name(call.tool_name),
            tool_input=args,
            tool_output=result,
            duration_ms=(time.perf_counter() - started) * 1000 if started is not None else 0,
            session_id=self.agent_ctx.turn_session_id,
            env=self.agent_ctx.agent.env,
        )
        if additional := post_result.get("additional_context"):
            return _inject_additional_context(result, additional)
        return result

    async def run_pre_hooks(
        self, call: ToolCallPart, args: dict[str, Any]
    ) -> dict[str, Any] | ToolDenied:
        """Run the pre-tool hooks for a call: their input changes, or their denial."""
        if self.hooks is None:
            return {}
        name = self._configured_name(call.tool_name)
        pre_result = await self.hooks.run_pre_tool_hooks(
            agent_name=self.agent_ctx.node_name,
            tool_name=name,
            tool_input=dict(args),
            session_id=self.agent_ctx.turn_session_id,
            env=self.agent_ctx.agent.env,
        )
        match pre_result.get("decision"):
            case "deny":
                reason = pre_result.get("reason", "Blocked by pre-tool hook")
                return ToolDenied(f"Tool {name!r} was blocked: {reason}")
            case "ask":
                self.asked_by_hook.add(call.tool_call_id)
            case _:
                pass
        return pre_result.get("modified_input") or {}

    def decided_for_session(self, tool_name: str) -> RememberedDecision | None:
        """What the user decided on every call of a tool for the session."""
        session = self.agent_ctx.session
        return session.overrides.tool_decisions.get(tool_name) if session is not None else None

    def _configured_name(self, called: str) -> str:
        """The name hooks know a tool by (a schema override may rename one for the model)."""
        return tool.name if (tool := self.tools.get(called)) else called


@dataclass
class Confirmation(AbstractCapability[Any]):
    """Asks the user about the calls the confirmation mode or a hook wants confirmed.

    It is the innermost of the capabilities. So a capability that asks about a call itself
    (``Permissions``: a risky command, a protected path) has done so: the user is asked once,
    and allowing a whole tool for the session never answers for the capability.
    """

    gate: ToolGate
    """The run's tool gate."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost")

    async def before_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Defer a call that waits for the user, unless they allowed the tool for the session.

        Raises:
            ApprovalRequired: The call waits for the user's decision (:func:`approval_handler`)
        """
        gate = self.gate
        asks = call.tool_call_id in gate.asked_by_hook or needs_approval(
            gate.tools.get(call.tool_name), gate.agent_ctx, tool_def
        )
        if (
            asks
            and not ctx.tool_call_approved
            and gate.decided_for_session(call.tool_name) != "approve"
        ):
            raise ApprovalRequired(metadata={ASKED_BY_AGENT_KEY: True})
        return args


def _hook_changes(metadata: object) -> dict[str, dict[str, Any]]:
    """What the pre-tool hooks changed, by tool, as kept in a call's approval metadata."""
    changes = metadata.get(HOOK_INPUT_KEY) if isinstance(metadata, dict) else None
    return changes if isinstance(changes, dict) else {}


def needs_approval(tool: Tool | None, agent_ctx: AgentContext, tool_def: ToolDefinition) -> bool:
    """Whether a call waits for the user's decision (the agent's confirmation mode).

    Args:
        tool: The agentpool tool called (None: a capability's, which asks for itself)
        agent_ctx: The run's agent context
        tool_def: pydantic-ai's definition of the tool
    """
    if tool_def.tool_kind in FRAMEWORK_TOOL_KINDS:
        return False
    match agent_ctx.native_agent.tool_confirmation_mode:
        case "always":
            return True
        case "never":
            return False
        case "per_tool":
            return tool is not None and tool.requires_confirmation


def approval_handler(gate: ToolGate) -> HandleDeferredToolCalls:
    """The capability that asks the user about the tool calls awaiting approval.

    An approved call runs (with the user's arguments, if edited); a denied one is reported
    to the model as ``outcome="denied"`` and the turn goes on. A denial that stops the turn
    denies the batch's remaining calls unasked and interrupts the turn once answered.

    A call a capability asks about is asked about each time: its request is narrower than
    the tool ("this command", "this path"), so neither an approval of the whole tool answers
    it nor can the user give one. pydantic-ai-harness's ``Permissions`` remembers approvals
    itself, by command or path; those are offered as a rule.

    A call may be deferred before the gate saw it: its tool is marked ``requires_approval``, a
    capability asks while validating it, or another tool makes the call. Its pre-tool hooks
    run here then, so that the user is asked about what would run.

    Args:
        gate: The run's tool gate
    """
    agent_ctx = gate.agent_ctx

    async def decide(ctx: RunContext[Any], requests: DeferredToolRequests) -> DeferredToolResults:
        decisions: dict[str, bool | DeferredToolApprovalResult] = {}
        metadata: dict[str, dict[str, Any]] = {}
        stopped = False
        for call in requests.approvals:
            name = call.tool_name
            if stopped:
                decisions[call.tool_call_id] = ToolDenied(Deny(stop=True).reason(name))
                continue
            request = requests.metadata.get(call.tool_call_id) or {}
            args = safe_args_as_dict(call)
            hooked = _hook_changes(request)
            # Asked by the agent, and about this tool: the capabilities had their say
            by_agent = bool(request.get(ASKED_BY_AGENT_KEY)) and name in hooked
            if name not in hooked:
                changes = await gate.run_pre_hooks(call, args)
                if isinstance(changes, ToolDenied):
                    decisions[call.tool_call_id] = changes
                    continue
                hooked = {**hooked, name: changes}
            rule = None if by_agent else _permission_rule(request)
            call_ctx = replace(
                agent_ctx,
                tool_name=name,
                tool_call_id=call.tool_call_id,
                tool_input=args | hooked[name],  # What would run
                rules=(rule,) if rule else (),
                once_only=not by_agent,
            )
            tool, tool_def = gate.tools.get(name), ctx.tools.get(name)
            description = (tool.description if tool else None) or (
                tool_def.description if tool_def else None
            )
            match await call_ctx.decide_tool(description or ""):
                case Approve(args=edited, rule=picked):
                    decisions[call.tool_call_id] = ToolApproved(override_args=edited)
                    if edited is not None:  # The user edited them as changed by the hooks
                        hooked = {**hooked, name: {}}
                    metadata[call.tool_call_id] = {
                        # Who approved it: harness's `Permissions` runs some calls for a person only
                        "approval": {"approved_by": "person", "remember": picked is not None},
                        HOOK_INPUT_KEY: hooked,
                    }
                case Deny() as denial:
                    decisions[call.tool_call_id] = ToolDenied(denial.reason(name))
                    stopped = denial.stop
        if stopped:
            agent_ctx.stop_turn()
        return DeferredToolResults(approvals=decisions, metadata=metadata)

    return HandleDeferredToolCalls(handler=decide)


def _permission_rule(request: Mapping[str, Any]) -> PermissionRule | None:
    """What harness's ``Permissions`` would remember of an approval (None: nothing).

    Its request names the subject (the command, the path written, the call). It never
    remembers a call that only a person may approve.
    """
    match request.get("permissions"):
        case {"person_only": True}:
            return None
        case {"subject": str() as subject}:
            return PermissionRule(subject=f"`{subject}`", lifetime="session")
        case _:
            return None
