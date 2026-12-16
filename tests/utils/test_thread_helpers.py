"""parallel_imap: results in order, computed a few items ahead on free-threaded Python."""

from contextlib import closing
from threading import Event, Lock, get_ident

import pytest

from agentpool.utils import thread_helpers
from agentpool.utils.thread_helpers import parallel_imap


@pytest.fixture(params=[False, True], ids=["standard", "free-threaded"])
def free_threaded(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    """Both code paths (threads work on a standard build too, just not in parallel)."""
    monkeypatch.setattr(thread_helpers, "FREE_THREADED", request.param)
    return request.param


def test_results_come_in_input_order(free_threaded: bool) -> None:
    assert list(parallel_imap(lambda n: n * n, range(50))) == [n * n for n in range(50)]
    assert list(parallel_imap(str, [])) == []
    assert list(parallel_imap(str, iter([1]), max_workers=1, ahead=1)) == ["1"]


def test_an_error_comes_with_the_result_it_belongs_to(free_threaded: bool) -> None:
    def checked(n: int) -> int:
        if n == 3:
            raise ValueError(n)
        return n

    results = parallel_imap(checked, range(10))
    assert [next(results) for _ in range(3)] == [0, 1, 2]
    with pytest.raises(ValueError, match="3"):
        next(results)


def test_a_caller_that_stops_early_computes_only_a_few_items_ahead(free_threaded: bool) -> None:
    called: list[int] = []
    lock = Lock()

    def recorded(n: int) -> int:
        with lock:
            called.append(n)
        return n

    with closing(parallel_imap(recorded, range(1000), max_workers=2, ahead=4)) as results:
        assert next(results) == 0
    if free_threaded:
        assert len(called) <= 4  # What was started ahead; the rest was cancelled
    else:
        assert called == [0]


def test_work_runs_in_other_threads_while_the_caller_holds_a_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(thread_helpers, "FREE_THREADED", True)
    second_started = Event()

    def worker(n: int) -> int:
        if n == 1:
            second_started.set()
        return get_ident()

    with closing(parallel_imap(worker, range(8), max_workers=2, ahead=2)) as results:
        first = next(results)  # Given out once two are ahead: the second was submitted
        assert first != get_ident()
        assert second_started.wait(timeout=10)


def test_on_a_standard_build_each_item_is_computed_when_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(thread_helpers, "FREE_THREADED", False)
    threads = set(parallel_imap(lambda _: get_ident(), range(5)))
    assert threads == {get_ident()}
