"""TodoTracker change notifications."""

import asyncio
import gc

from agentpool.utils.todos import TodoTracker


async def test_failing_change_callback_does_not_leave_an_unretrieved_exception() -> None:
    async def on_change(_tracker: TodoTracker) -> None:
        raise RuntimeError("listener failed")

    loop = asyncio.get_running_loop()
    unretrieved: list[dict] = []
    loop.set_exception_handler(lambda _loop, ctx: unretrieved.append(ctx))
    tracker = TodoTracker(on_change=on_change)
    tracker.add("write tests")
    await asyncio.sleep(0.01)
    gc.collect()
    await asyncio.sleep(0)
    assert not unretrieved
