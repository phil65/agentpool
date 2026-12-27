"""Tool wrapping utilities for pydantic-ai integration."""

from dataclasses import dataclass, replace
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
    from agentpool.hooks import HookResult
    from agentpool.tools.base import Tool


HOOK_INPUT_KEY = "hook_input"
"""Approval metadata key of the pre-tool hooks' input changes (applied once approved).

Its presence says that the hooks have run for the call.
"""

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
    AgentContext, which is injected per call. Hooks and approval are up to :class:`ToolGate`.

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
    """The agent's tool hooks and confirmation mode, for every tool of a run.

    That is agentpool's own tools as well as those pydantic-ai capabilities bring. It is the
    outermost of the capabilities: the pre-tool hooks see a call first, and what they change
    is what the other capabilities (``Permissions``, ...) judge.
    """

    agent_ctx: AgentContext
    """The run's agent context."""

    tools: Mapping[str, Tool]
    """agentpool's own tools by the name the model calls them."""

    hooks: NativeAgentHookManager | None = None
    """The agent's pre and post tool hooks."""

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
        """Pre-tool hooks and the user's decision, then the call, then the post-tool hooks.

        A hook's denial is returned as ``ToolDenied``: the model is told and goes on.

        Raises:
            ApprovalRequired: The call waits for the user's decision (:func:`approval_handler`)
        """
        changes = await self._before(ctx, call.tool_name, tool_def, args)
        if isinstance(changes, ToolDenied):
            return changes
        args = args | changes
        start_time = time.perf_counter()
        try:
            result = await handler(args)
        except ApprovalRequired as request:  # A capability asks: the hooks have run already
            raise ApprovalRequired(
                metadata={**(request.metadata or {}), HOOK_INPUT_KEY: changes}
            ) from request
        if self.hooks is None or isinstance(result, ToolDenied):
            return result
        post_result = await self.hooks.run_post_tool_hooks(
            agent_name=self.agent_ctx.node_name,
            tool_name=self._configured_name(call.tool_name),
            tool_input=args,
            tool_output=result,
            duration_ms=(time.perf_counter() - start_time) * 1000,
            session_id=self.agent_ctx.turn_session_id,
            env=self.agent_ctx.agent.env,
        )
        if additional := post_result.get("additional_context"):
            return _inject_additional_context(result, additional)
        return result

    async def _before(
        self, ctx: RunContext[Any], called: str, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any] | ToolDenied:
        """Pre-tool hooks and the user's decision: the hooks' input changes, or their denial.

        The hooks run once per call. Asking defers the call through pydantic-ai; the approved
        call comes back (``tool_call_approved``) with the hooks' changes kept in the approval.
        A call approved before the hooks saw it (``requires_approval``, or a capability that
        asks while validating it) goes through them now, but isn't asked about again.
        """
        if ctx.tool_call_approved:
            approval = ctx.tool_call_metadata
            if isinstance(approval, dict) and isinstance(
                kept := approval.get(HOOK_INPUT_KEY), dict
            ):
                return kept
        name = self._configured_name(called)
        pre_result: HookResult = {}
        if self.hooks:
            pre_result = await self.hooks.run_pre_tool_hooks(
                agent_name=self.agent_ctx.node_name,
                tool_name=name,
                tool_input=dict(args),
                session_id=self.agent_ctx.turn_session_id,
                env=self.agent_ctx.agent.env,
            )
        changes = pre_result.get("modified_input") or {}
        decision = pre_result.get("decision")
        if decision == "deny":
            reason = pre_result.get("reason", "Blocked by pre-tool hook")
            return ToolDenied(f"Tool {name!r} was blocked: {reason}")
        asks = decision == "ask" or needs_approval(self.tools.get(called), self.agent_ctx, tool_def)
        if asks and not ctx.tool_call_approved and not self._approved_for_session(called):
            raise ApprovalRequired(metadata={HOOK_INPUT_KEY: changes, ASKED_BY_AGENT_KEY: True})
        return changes

    def _configured_name(self, called: str) -> str:
        """The name hooks know a tool by (a schema override may rename one for the model)."""
        return tool.name if (tool := self.tools.get(called)) else called

    def _approved_for_session(self, tool_name: str) -> bool:
        """Whether the user allowed every call of a tool for the session.

        Such a call isn't deferred: coming back as approved, it would pass a capability that
        has yet to ask about it (a risky command, a protected path).
        """
        session = self.agent_ctx.session
        if session is None:
            return False
        return session.overrides.tool_decisions.get(tool_name) == "approve"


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


def approval_handler(agent_ctx: AgentContext, tools: Mapping[str, Tool]) -> HandleDeferredToolCalls:
    """The capability that asks the user about the tool calls awaiting approval.

    An approved call runs (with the user's arguments, if edited); a denied one is reported
    to the model as ``outcome="denied"`` and the turn goes on. A denial that stops the turn
    denies the batch's remaining calls unasked and interrupts the turn once answered.

    A call a capability asks about is asked about each time: its request is narrower than
    the tool ("this command", "this path"), so neither an approval of the whole tool answers
    it nor can the user give one. pydantic-ai-harness's ``Permissions`` remembers approvals
    itself, by command or path; those are offered as a rule.

    Args:
        agent_ctx: The run's agent context
        tools: agentpool's own tools by the name the model calls them
    """

    async def decide(ctx: RunContext[Any], requests: DeferredToolRequests) -> DeferredToolResults:
        decisions: dict[str, bool | DeferredToolApprovalResult] = {}
        metadata: dict[str, dict[str, Any]] = {}
        stopped = False
        for call in requests.approvals:
            if stopped:
                decisions[call.tool_call_id] = ToolDenied(Deny(stop=True).reason(call.tool_name))
                continue
            request = requests.metadata.get(call.tool_call_id) or {}
            hook_input = request.get(HOOK_INPUT_KEY)
            tool_def = ctx.tools.get(call.tool_name)
            by_capability = not request.get(ASKED_BY_AGENT_KEY) and not (
                # The tool itself needs approval, and nobody else has a say in the call
                tool_def is not None and tool_def.kind == "unapproved" and not request
            )
            rule = _permission_rule(request) if by_capability else None
            call_ctx = replace(
                agent_ctx,
                tool_name=call.tool_name,
                tool_call_id=call.tool_call_id,
                tool_input=safe_args_as_dict(call) | (hook_input or {}),  # What would run
                rules=(rule,) if rule else (),
                once_only=by_capability,
            )
            tool = tools.get(call.tool_name)
            description = (tool.description if tool else None) or (
                tool_def.description if tool_def else None
            )
            match await call_ctx.decide_tool(description or ""):
                case Approve(args=args, rule=picked):
                    decisions[call.tool_call_id] = ToolApproved(override_args=args)
                    # Who approved it: harness's `Permissions` runs some calls for a person only
                    approval = {"approved_by": "person", "remember": picked is not None}
                    metadata[call.tool_call_id] = {"approval": approval}
                    if hook_input is not None:
                        # Not on top of the user's arguments, which they edited as changed
                        changes = hook_input if args is None else {}
                        metadata[call.tool_call_id][HOOK_INPUT_KEY] = changes
                case Deny() as denial:
                    decisions[call.tool_call_id] = ToolDenied(denial.reason(call.tool_name))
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
