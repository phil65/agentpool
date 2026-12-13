"""ACP v2 Client handler for receiving session updates and agent requests."""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aclientp.schema.v2 import (
    AvailableCommandsUpdate,
    BooleanSessionConfigOption,
    CancelledPermissionOutcome,
    Command,
    CommandPermissionSubject,
    ConfigOptionUpdate,
    DeclineElicitationResponse,
    IdleStateSessionUpdate,
    OtherStateSessionUpdate,
    ReplayComplete,
    RequestPermissionResponse,
    RequiresActionStateSessionUpdate,
    RunningStateSessionUpdate,
    SelectedPermissionOutcome,
    SelectSessionConfigOption,
    SessionInfoUpdate,
    TextCommandInput,
    ToolCallPermissionSubject,
    UnknownStateSessionUpdate,
    UsageUpdate,
    is_set,
)
from aclientp.v2.client import Client
import anyio
from pydantic_ai import PartDeltaEvent, TextPartDelta

from agentpool.log import get_logger
from agentpool.mcp_server.tool_bridge import DEFAULT_ROUTE
from agentpool.tools.decisions import Approve, Deny


if TYPE_CHECKING:
    from collections.abc import Sequence

    from aclientp.schema.v2 import (
        AvailableCommand,
        CompleteElicitationNotification,
        CreateElicitationRequest,
        CreateElicitationResponse,
        JsonValue,
        PermissionOption,
        QuotaStatusUpdateNotification,
        RequestPermissionRequest,
        UpdateSessionNotification,
    )
    from slashed import Command as SlashedCommand

    from agentpool.agents.acp_agent import ACPAgent

logger = get_logger(__name__)


class ACPClientHandler(Client):
    """ACP v2 client handler that collects session updates and handles agent requests.

    Routes each ACP session's updates and requests to its state
    (``ACPAgent._states``): the agent runs a session on the ACP server per pool
    session, all over one connection.
    """

    def __init__(self, agent: ACPAgent[Any]) -> None:
        self._agent = agent

    async def session_update(self, params: UpdateSessionNotification) -> None:
        """Handle ``session/update`` notifications from the agent.

        Lifecycle and metadata updates (``state_update``, ``config_option_update``,
        ``available_commands_update``, ``session_info_update``, ``usage_update``,
        ``replay_complete``) update session state directly. Stream updates (text
        chunks, thoughts, tool calls, plans, notices, compaction, prompt
        suggestions) are queued for consumption by the active stream adapter or
        replay accumulator.
        """
        if (state := self._agent._states.get(params.session_id)) is None:
            logger.debug("Update of an ACP session not ours", session_id=params.session_id)
            return

        match params.update:
            case ConfigOptionUpdate(config_options=new_options):
                old_by_id: dict[str, str | bool] = {
                    o.config_id: o.current_value
                    for o in state.config_options
                    if isinstance(o, SelectSessionConfigOption | BooleanSessionConfigOption)
                }
                state.config_options = list(new_options)
                for opt in new_options:
                    if isinstance(opt, SelectSessionConfigOption | BooleanSessionConfigOption):
                        old_val = old_by_id.get(opt.config_id)
                        if old_val != opt.current_value:
                            await self._agent.update_state(
                                config_id=opt.config_id,
                                value_id=opt.current_value,
                                session_id=state.pool_session_id,
                            )
                state.update_event.set()

            case AvailableCommandsUpdate() as update:
                state.available_commands = update
                self._populate_command_store(update.available_commands)
                # Emit to parent session - remote commands will be merged with local ones.
                # The "way back" works because session.split_commands() only extracts
                # LOCAL commands; remote commands pass through to the agent prompt.
                await self._agent.state_updated.emit(update)
                logger.debug("Available commands updated", count=len(update.available_commands))
                state.update_event.set()

            case SessionInfoUpdate() as info_update:
                if is_set(info_update.title):
                    state.title = info_update.title
                if is_set(info_update.updated_at):
                    state.updated_at = info_update.updated_at
                state.update_event.set()

            case UsageUpdate() as usage_update:
                # A patch: an omitted field keeps the last value, None clears it.
                if is_set(usage_update.used):
                    state.context_used = usage_update.used
                if is_set(usage_update.size):
                    state.context_size = usage_update.size
                if is_set(usage_update.cost):
                    state.session_cost = usage_update.cost
                state.update_event.set()

            case ReplayComplete():
                if state.is_loading:
                    state.mark_replay_complete()
                state.update_event.set()

            case IdleStateSessionUpdate() as idle:
                state.foreground_state = idle.state
                state.background = is_set(idle.background) and bool(idle.background)
                state.add_idle(idle)

            case (
                RunningStateSessionUpdate()
                | RequiresActionStateSessionUpdate()
                | UnknownStateSessionUpdate()
                | OtherStateSessionUpdate()
            ) as state_upd:
                state.foreground_state = state_upd.state
                if not isinstance(state_upd, OtherStateSessionUpdate):
                    background = state_upd.background
                    state.background = is_set(background) and bool(background)
                state.update_event.set()

            case _:
                state.add_update(params.update)
                state.update_event.set()

    async def request_permission(
        self, params: RequestPermissionRequest
    ) -> RequestPermissionResponse:
        """Handle v2 ``session/request_permission`` via callback or InputProvider."""
        name, tool_call_id, args = _permission_details(params)
        logger.info("Permission requested", tool_name=name)
        # Check auto_approve FIRST, before any forwarding
        # This ensures "bypass permissions" mode works even for nested ACP agents
        if self._agent.auto_approve and (
            option_id := _option_of(params.options, "allow_once", "allow_always")
        ):
            logger.debug("Auto-granting permission (auto_approve=True)", tool_name=name)
            return _selected(option_id)

        state = self._agent._states.get(params.session_id)
        pool_session_id = state.pool_session_id if state is not None else None
        # Try callback second (forwards to the parent session for nested ACP agents)
        if callback := self._agent.permission_callback(pool_session_id):
            try:
                logger.debug("Forwarding permission via callback", tool_name=name)
                response = await callback(params)
                logger.debug(
                    "Permission response received",
                    tool_name=name,
                    outcome=response.outcome.outcome,
                )
            except Exception:
                logger.exception("Failed to forward permission via callback")
            else:
                return response

        # The turn of this session: its context and input provider
        route = pool_session_id if pool_session_id is not None else DEFAULT_ROUTE
        base = self._agent._tool_bridge.context(route) or self._agent.get_context()
        input_provider = (state.input_provider if state else None) or base.input_provider
        if input_provider:
            ctx = replace(
                base,
                input_provider=input_provider,
                tool_call_id=tool_call_id,
                tool_name=name,
                tool_input=args,
            )
            try:
                decision = await ctx.decide_tool(name)
            except Exception:
                logger.exception("Failed to get permission via input provider")
                return _cancelled()
            # Answered with the agent's own options, by kind ("cancelled" means the
            # prompt turn was cancelled, so it only answers a denial that stops)
            match decision:
                case Approve(scope="session"):
                    option_id = _option_of(params.options, "allow_always", "allow_once")
                case Approve():
                    option_id = _option_of(params.options, "allow_once", "allow_always")
                case Deny(stop=False, scope="session"):
                    option_id = _option_of(params.options, "reject_always", "reject_once")
                case Deny(stop=False):
                    option_id = _option_of(params.options, "reject_once", "reject_always")
                case Deny(stop=True):
                    ctx.stop_turn()
                    option_id = None
            if option_id is None:
                return _cancelled()
            return _selected(option_id)

        logger.debug("Denying permission (no input provider)", tool_name=name)
        return _cancelled()

    async def create_elicitation(
        self, params: CreateElicitationRequest
    ) -> CreateElicitationResponse:
        """Decline elicitation by default."""
        return DeclineElicitationResponse()

    async def complete_elicitation(self, params: CompleteElicitationNotification) -> None:
        """Ignore elicitation complete notifications."""

    async def quota_status_update(self, params: QuotaStatusUpdateNotification) -> None:
        """The remote agent's new quota snapshot: it replaces the agent's."""
        from agentpool.agents.acp_agent.acp_converters import acp_to_native_quota

        await self._agent.receive_quota(acp_to_native_quota(params.pools))

    async def ext_method(self, method: str, params: JsonValue) -> JsonValue:
        """Handle extension methods."""
        logger.debug("Extension method called", method=method)
        return {"ok": True, "method": method}

    async def ext_notification(self, method: str, params: JsonValue) -> None:
        """Handle extension notifications."""
        logger.debug("Extension notification", method=method)

    def _populate_command_store(self, commands: Sequence[AvailableCommand]) -> None:
        """Populate the agent's command store with remote ACP slash commands."""
        store = self._agent.command_store
        for cmd in commands:
            if isinstance(cmd, Command):
                store.register_command(self._create_acp_command(cmd), replace=True)
        logger.debug("Populated command store", command_count=len(store.list_commands()))

    def _create_acp_command(self, cmd: Command) -> SlashedCommand:
        """Create a slashed Command from an ACP v2 Command."""
        from slashed import Command as SlashedCommand

        async def run_cmd(ctx: Any, args: list[str], kwargs: dict[str, str]) -> None:
            """Execute the remote ACP slash command."""
            args_str = " ".join(args) if args else ""
            if kwargs:
                kwargs_str = " ".join(f"{k}={v}" for k, v in kwargs.items())
                args_str = f"{args_str} {kwargs_str}".strip()
            prompt = f"/{cmd.name} {args_str}".strip()
            async for event in self._agent.run_stream(
                prompt, session=self._agent._explicit_session
            ):
                match event:
                    case PartDeltaEvent(delta=TextPartDelta(content_delta=delta)):
                        await ctx.print(delta)

        usage = cmd.input.hint if isinstance(cmd.input, TextCommandInput) else None
        return SlashedCommand.from_raw(
            run_cmd,
            name=cmd.name,
            description=cmd.description,
            category="remote",
            usage=usage,
        )


def _permission_details(params: RequestPermissionRequest) -> tuple[str, str | None, dict[str, Any]]:
    """Extract (tool_name, tool_call_id, tool_input) from a v2 permission request."""
    subject = params.subject if is_set(params.subject) else None
    match subject:
        case ToolCallPermissionSubject(tool_call=tc):
            tc_name = (
                tc.name
                if is_set(tc.name) and tc.name
                else tc.title
                if is_set(tc.title) and tc.title
                else None
            )
            name = tc_name or params.title or "operation"
            args = tc.raw_input if is_set(tc.raw_input) and isinstance(tc.raw_input, dict) else {}
            return name, tc.tool_call_id, args
        case CommandPermissionSubject(command=command, cwd=cwd, tool_call_id=raw_tc_id):
            name = params.title or command or "command"
            tc_id = raw_tc_id if is_set(raw_tc_id) and raw_tc_id else None
            return name, tc_id, {"command": command, "cwd": cwd}
        case _:
            return params.title or "operation", None, {}


def _selected(option_id: str) -> RequestPermissionResponse:
    return RequestPermissionResponse(outcome=SelectedPermissionOutcome(option_id=option_id))


def _cancelled() -> RequestPermissionResponse:
    return RequestPermissionResponse(outcome=CancelledPermissionOutcome())


def _option_of(options: Sequence[PermissionOption], *kinds: str) -> str | None:
    """The ID of the first offered option of the first of ``kinds`` there is one of."""
    for kind in kinds:
        for option in options:
            if option.kind == kind:
                return option.option_id
    return None


if __name__ == "__main__":
    from agentpool.agents.acp_agent import ACPAgent

    async def main() -> None:
        """Demo: Basic call to an ACP agent."""
        args = ["run", "agentpool", "serve-acp"]
        cwd = str(Path.cwd())
        async with ACPAgent(command="uv", args=args, cwd=cwd, event_handlers=["detailed"]) as agent:
            print("Response (streaming): ", end="", flush=True)
            await agent.run("Say hello briefly.")

    anyio.run(main)
