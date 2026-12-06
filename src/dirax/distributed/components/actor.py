import logging
import time
import uuid
from collections.abc import Callable
from typing import ClassVar

import ray
from echo import TcpClient
from ray import ObjectRef
from ray.actor import ActorHandle
from ray.exceptions import GetTimeoutError, RayActorError, RayError

from dirax.acting.roller import Roller
from dirax.distributed.placement.component import Behaviour
from dirax.metrics.collector import MetricRecorder
from dirax.metrics.timer import AggregatedElapsed, Timer

logger = logging.getLogger(__name__)

PING_INTERVAL = 0.1
PING_TIMEOUT = 5.0
# Upper-bound for extra safety so it doesn't retry forever.
# max_restarts should be set in `ActorMonitor` which overrides this.
MAX_RAY_RESTARTS = 20


class Actor:
    """One thread per roller. Rollers are built here, not shipped here."""

    RAY_OPTIONS: ClassVar[Behaviour] = {"max_concurrency": 2, "max_restarts": MAX_RAY_RESTARTS}
    """``run`` holds a thread for the life of the run, so ``close`` needs the second one."""

    def __init__(
        self,
        make_roller: Callable[[], Roller],
        make_replay_client: Callable[[], TcpClient],
        metric_recorder: MetricRecorder,
    ):
        self.roller = make_roller()
        self.replay_client = make_replay_client()
        self.metric_recorder = metric_recorder

        self.timer = Timer(AggregatedElapsed)
        self.stop = False
        self.instance = uuid.uuid4().hex

    # TODO: how to support inference servers with actors running in the background
    @ray.method
    def run(self) -> None:
        try:
            while not self.stop:
                with self.timer("rollout_time"):
                    trajectory, metrics = self.roller.rollout()
                with self.timer("replay_send_time"):
                    self.replay_client.send(trajectory)  # ty: ignore[invalid-argument-type]

                metrics = {**metrics, **self.timer.dump()}
                self.metric_recorder.record(metrics, self.roller.num_transitions)
        finally:
            self.roller.close()
            self.replay_client.close()
            self.metric_recorder.close()

    @ray.method
    def ping(self) -> str:
        """Names this incarnation, so a caller can tell a restarted actor from the one it replaced."""
        return self.instance

    @ray.method
    def close(self) -> None:
        """Asks the loop to stop after the rollout it is on, and returns without waiting for it."""
        self.stop = True


# TODO:
#  - restart budget is a lifetime total, spaced out OOMs may be tolerable so may want to make the budget windowed
#  - restarted actors re-use the same seed
class ActorMonitor:
    RAY_OPTIONS: ClassVar[Behaviour] = {"max_concurrency": 2}
    """``run`` holds a thread for the life of the run, so ``close`` needs the second one."""

    def __init__(
        self,
        actors: list[ActorHandle[Actor]],
        max_restarts: int,
        metric_recorder: MetricRecorder,
        restart_timeout: float = 300.0,
    ):
        """
        Monitors the actors `run` methods for crashes. Restarts actors and surfaces errors if crashes occur.
        Args:
            actors: a list of `Actor`s to monitor.
            max_restarts: the max number of restarts each actor has before killing the experiment.
            metric_recorder: used to report the number of restarts.
            restart_timeout: if an actor has not restarted within this time then kill the experiment.
        """
        self.actors = actors
        self.remaining_restarts = {actor: max_restarts for actor in actors}
        self.metric_recorder = metric_recorder
        self.restart_timeout = restart_timeout
        self.num_restarts = 0
        self.stop = False

        self.actor_ids = {actor: actor.ping.remote() for actor in actors}

    @ray.method
    def run(self) -> None:
        """Starts all actors, monitors them for crashes and restarts them up to `max_restarts`."""
        try:
            starting = [] if self.stop else self.actors  # a close that came first is not undone by starting them
            futures: dict[ObjectRef, ActorHandle[Actor]] = {actor.run.remote(): actor for actor in starting}
            errors: list[Exception] = []

            while futures:
                done, _ = ray.wait(list(futures), num_returns=1)
                actor = futures.pop(done[0])
                try:
                    ray.get(done[0])
                except RayError as e:
                    restarted = self._handle_failure(actor, e, errors)
                    if restarted is not None:
                        futures[restarted] = actor
        finally:
            for actor in self.actors:
                ray.kill(actor, no_restart=True)
            self.metric_recorder.close()

        if errors:
            raise ExceptionGroup("actors failed", errors)

    def _handle_failure(self, actor: ActorHandle[Actor], error: RayError, errors: list[Exception]) -> ObjectRef | None:
        """Restarts a failed actor, returning its new ``run``, or None if it is not to be restarted."""
        exhausted = self.remaining_restarts[actor] == 0
        if self.stop or exhausted:
            errors.append(error)
            if not self.stop:  # exceeded max restarts, stop every actor and collect their errors
                self._stop_actors()
            return None

        self.remaining_restarts[actor] -= 1
        self.num_restarts += 1
        self.metric_recorder.record({"actor_restarts": self.num_restarts})
        logger.warning("Restarting actor %s. It died with %s: %s", actor, type(error).__name__, error)

        if not isinstance(error, RayActorError):  # the process is still up, with everything ``run`` released
            ray.kill(actor, no_restart=False)
        if not self._await_restart(actor) and not self.stop:  # actor failed to restart, stop and raise
            errors.append(error)
            self._stop_actors()
            return None
        if self.stop:  # a close arrived while waiting, and went to the incarnation that was replaced
            return None
        return actor.run.remote()

    def _id_or_none(self, request: ObjectRef) -> str | None:
        try:
            return ray.get(request, timeout=PING_TIMEOUT)
        except (TimeoutError, RayActorError):
            return None

    def _await_restart(self, actor: ActorHandle[Actor]) -> bool:
        """ray.kill is asynchronous, so wait for a different ping response to confirm the restart.

        returns: True if the actor was restarted, false otherwise.
        """
        deadline = time.monotonic() + self.restart_timeout
        prev_id = self._id_or_none(self.actor_ids[actor])

        while time.monotonic() < deadline:
            if self.stop:
                return False

            id_request = actor.ping.remote()
            curr_id = self._id_or_none(id_request)
            if curr_id is not None and curr_id != prev_id:
                self.actor_ids[actor] = id_request
                return True
            time.sleep(PING_INTERVAL)
        return False

    @ray.method
    def close(self) -> None:
        """Asks every actor to stop and returns without waiting; ``run`` returns once they all have."""
        self._stop_actors()

    def _stop_actors(self) -> None:
        self.stop = True
        for actor in self.actors:
            actor.close.remote()
