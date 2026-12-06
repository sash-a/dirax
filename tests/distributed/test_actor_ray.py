"""A real `Actor` in a real worker, which `test_actor.py` cannot show.

That file holds an Actor to its loop with doubles in one process. What only a placed one has is
the second thread Ray reserves for ``close``, a process that can be taken away from under it, and
a param store whose waiting reader is gone when the process is. Those are what is checked here,
with the Roller and the replay client as files a worker can write and this process can read.
"""

import threading
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
import ray
from conftest import Recorded, settled
from ray.exceptions import RayActorError
from rolling import FileClient, FileRecorder, FileRoller, Reader, lines

from dirax.distributed.components.actor import Actor, ActorMonitor
from dirax.distributed.components.params import RayParamStore
from dirax.distributed.placement.placement import Placement
from dirax.types import VersionedParams

JOIN = 30.0


@pytest.fixture(scope="module")
def cluster() -> Iterator[None]:
    job = {"PYTHONPATH": str(Path(__file__).parent)}
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, log_to_driver=False, runtime_env={"env_vars": job})
    yield
    ray.shutdown()


def place(directory: Path):
    directory.mkdir()
    name = str(directory)
    return (
        Placement(num_cpus=0)
        .apply(Actor)
        .remote(partial(FileRoller, name), partial(FileClient, name), FileRecorder(name))
    )


def restarted(handle: object, previous: str) -> bool:
    """Waits for an answer from a different incarnation, since a kill is not over when it returns."""

    def answer() -> str | None:
        try:
            return ray.get(handle.ping.remote(), timeout=JOIN)  # ty: ignore[unresolved-attribute]
        except RayActorError:
            return None

    settled(lambda: answer() not in (None, previous), timeout=JOIN)
    return answer() not in (None, previous)


def test_an_actor_in_its_own_process_stops_when_asked_from_the_thread_ray_reserved_for_it(
    cluster: None, tmp_path: Path
) -> None:
    """``run`` holds one thread for the life of the run, so a ``close`` that had to wait for it
    would never be heard. Releasing is still ``run``'s own job on its way out."""
    actor = place(tmp_path / "actor")
    running = actor.run.remote()
    settled(lambda: lines(tmp_path / "actor" / "rollouts") > 2, timeout=JOIN)

    ray.get(actor.close.remote(), timeout=JOIN)
    ray.get(running, timeout=JOIN)

    for released in ("roller.closed", "client.closed", "recorder.closed"):
        assert (tmp_path / "actor" / released).exists()
    assert lines(tmp_path / "actor" / "sent") == lines(tmp_path / "actor" / "rollouts")


def test_a_real_actor_taken_out_from_under_a_run_is_restarted_and_carries_on(cluster: None, tmp_path: Path) -> None:
    """The feature's purpose: the process dies mid-run, the monitor brings back an Actor built
    from the same factories, and its rollouts carry on where the run is."""
    actor = place(tmp_path / "actor")
    recorder = Recorded()
    monitor = ActorMonitor([actor], 3, recorder)
    raised: list[BaseException] = []

    def run() -> None:
        try:
            monitor.run()  # ty: ignore[call-non-callable]
        except ExceptionGroup as e:
            raised.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    rollouts = tmp_path / "actor" / "rollouts"
    settled(lambda: lines(rollouts) > 2, timeout=JOIN)

    before = lines(rollouts)
    ray.kill(actor, no_restart=False)
    settled(lambda: monitor.num_restarts == 1, timeout=JOIN)
    settled(lambda: lines(rollouts) > before + 2, timeout=JOIN)
    resumed = lines(rollouts) > before + 2
    monitor.close()  # ty: ignore[call-non-callable]
    thread.join(timeout=JOIN)

    assert resumed
    assert not thread.is_alive()
    assert raised == []
    assert [metrics for metrics, _ in recorder.records] == [{"actor_restarts": 1}]
    with pytest.raises(RayActorError):
        ray.get(actor.ping.remote(), timeout=JOIN)


def test_a_restarted_reader_is_handed_the_next_publish_and_not_a_dead_readers_wait(cluster: None) -> None:
    """A reader always has a request parked on the store. When its process is taken away that
    request is still there, and if it is first in line it takes the next publish for itself. The
    restarted reader then reads nothing until a publish after that."""
    store = ray.remote(num_cpus=0, max_restarts=0)(RayParamStore).remote([0])
    reader = ray.remote(num_cpus=0, max_restarts=-1)(Reader).remote(store, 0)
    first = ray.get(reader.ping.remote(), timeout=JOIN)  # ty: ignore[unresolved-attribute]

    ray.kill(reader, no_restart=False)  # ty: ignore[invalid-argument-type]
    assert restarted(reader, first)  # the new one, whose request is parked
    ray.get(store.publish.remote(VersionedParams({}, 0)))

    assert ray.get(reader.read.remote(5.0), timeout=JOIN) == 0  # ty: ignore[unresolved-attribute]
