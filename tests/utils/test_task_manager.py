"""TaskManager edge cases."""

import asyncio
from datetime import timedelta
import gc
import time
import warnings

from agentpool.utils.tasks import TaskManager


def test_run_background_without_a_loop_still_waits_for_the_delay() -> None:
    manager = TaskManager()
    ran: list[bool] = []

    async def job() -> None:
        ran.append(True)

    with warnings.catch_warnings():
        # The delay wrapper must not be left un-awaited ("coroutine ... never awaited").
        warnings.simplefilter("error", RuntimeWarning)
        before = time.monotonic()
        manager.run_background(job(), delay=timedelta(seconds=0.2))
        elapsed = time.monotonic() - before
        gc.collect()
    assert ran, "the coroutine ran"
    assert elapsed >= 0.2, "the delay is honoured"


async def test_fire_and_forget_retrieves_task_exceptions() -> None:
    manager = TaskManager()

    async def boom() -> None:
        raise ValueError("boom")

    loop = asyncio.get_running_loop()
    unretrieved: list[dict] = []
    loop.set_exception_handler(lambda _loop, ctx: unretrieved.append(ctx))
    manager.fire_and_forget(boom())
    await asyncio.sleep(0.01)
    gc.collect()
    await asyncio.sleep(0)
    assert not unretrieved, "the task's exception was retrieved (and logged)"


async def test_cleanup_tasks_also_waits_for_tasks_started_meanwhile() -> None:
    manager = TaskManager()
    done: list[str] = []

    async def late() -> None:
        await asyncio.sleep(0.05)
        done.append("late")

    async def spawner() -> None:
        await asyncio.sleep(0.01)
        manager.create_task(late())

    manager.create_task(spawner())
    await manager.cleanup_tasks()
    assert done == ["late"]
    assert not manager.is_busy()
