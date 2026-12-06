import threading
import time
from typing import ClassVar, Protocol

import numpy as np
import ray

from dirax.checkpointing.resumer import Progress, Resumer
from dirax.distributed.components.checkpointer import RayCheckpointer
from dirax.distributed.components.echo import ReplayServer
from dirax.distributed.components.update_rule import DistributedUpdateRule
from dirax.distributed.placement.component import Behaviour
from dirax.metrics.collector import MetricRecorder
from dirax.metrics.timer import AggregatedElapsed, Timer
from dirax.params.params import ParamSink
from dirax.types import PRNGKey, Trajectory, UpdateState


class Stopper(Protocol):
    """Asked before every update whether this run should end where it is."""

    def should_stop(self) -> bool:
        """True to end the run now, saving and closing as usual."""
        ...


class NeverStop:
    """The default stopper, never stops a run, allows it to run until its update budget is completed."""

    def should_stop(self) -> bool:
        return False


class Trainer[S: UpdateState, T: Trajectory]:
    """Pulls stacked trajectories from an iterator, updates, publishes params."""

    RAY_OPTIONS: ClassVar[Behaviour] = {"max_restarts": 0, "max_concurrency": 2}
    """``run`` holds a thread for the life of the run, so ``stop`` needs the second one."""

    def __init__(
        self,
        num_updates: int,
        timesteps_per_device: int,
        key: PRNGKey,
        rule: DistributedUpdateRule[S, T],
        replay: ReplayServer,
        param_sink: ParamSink,
        metric_recorder: MetricRecorder,
        checkpointer: RayCheckpointer[S],
        resumer: Resumer[S] | None = None,
        stopper: Stopper | None = None,
    ):
        mesh, model_sharding, data_sharding = rule.shardings()

        if resumer is None:
            self.state = rule.init(key, model_sharding)
            self.completed_updates = 0
        else:
            resumed = resumer.restore(rule.abstract(key, model_sharding))
            self.state = resumed.state
            self.completed_updates = resumed.progress.update
            # Set this ASAP so that you don't overwrite any actor steps
            if resumer.resume_at_checkpointed_step:
                metric_recorder.set_step(resumed.progress.timestep)

        self.num_updates = num_updates
        self.timesteps_per_update = timesteps_per_device * data_sharding.mesh.devices.size

        self.param_sink = param_sink
        self.param_sink.publish(self.state.params)  # Ahead of the compile: every Actor waits on this one.

        self.metric_recorder = metric_recorder
        self.timer = Timer(AggregatedElapsed)
        self.checkpointer = checkpointer

        self.update_fn = rule.compiled(mesh, model_sharding, data_sharding)

        self.replay_servers = replay.servers(list(data_sharding.mesh.devices.flat))
        self.dataset = replay.dataset(self.replay_servers, data_sharding)

        self.stopper = stopper or NeverStop()
        self.stopping = False

    @ray.method
    def run(self) -> None:
        try:
            for _ in range(self.num_updates - self.completed_updates):
                # Before the update rather than after, so a run told to stop does not pay for one more.
                if self.stopping or self.stopper.should_stop():
                    break

                start_time = time.monotonic()
                with self.timer("traj_wait_time"):
                    batch = next(self.dataset, None)
                if batch is None:
                    if self.stopping:  # closed while waiting for batch and the replay server was also closed
                        break
                    raise RuntimeError("The replay servers closed, but the Trainer had not been asked to stop.")
                trajectory, roller_version, replay_metrics = batch

                with self.timer("update_dispatch_time"):
                    self.state, learn_metrics = self.update_fn(self.state, trajectory)

                self.completed_updates += 1
                timestep = self.completed_updates * self.timesteps_per_update

                # TODO: may need to put this on a thread to fully overlap with the update
                with self.timer("param_publish_time"):
                    trainer_version = self.param_sink.publish(self.state.params)

                # TODO:
                # checkpointing with metrics what is useful to add here and adding return in evaluator
                with self.timer("checkpointing_time"):
                    self.checkpointer.save(
                        self.completed_updates,
                        self.state,
                        None,
                        metadata=Progress(self.completed_updates, timestep).to_metadata(),
                    )

                sps = self.timesteps_per_update / (time.monotonic() - start_time)
                versions = {"staleness": np.mean(trainer_version - roller_version)}
                self.metric_recorder.record(
                    {
                        **replay_metrics,
                        **learn_metrics,
                        **versions,
                        **self.timer.dump(),
                        "learned_steps_per_second": sps,
                    }
                )

            final = Progress(self.completed_updates, self.completed_updates * self.timesteps_per_update)
            self.checkpointer.save(self.completed_updates, self.state, None, metadata=final.to_metadata(), force=True)

        finally:
            # Actors keep sending after the last update, so we need to keep the server replying with
            # ACKS so the actor don't get and can gracefully shutdown.
            threading.Thread(target=self._drain, daemon=True, name="trainer-discard").start()
            self.metric_recorder.close()
            self.checkpointer.wait()

    def _drain(self) -> None:
        for _ in self.dataset:
            pass

    @ray.method
    def close(self) -> None:
        """Asks the loop to stop and returns without waiting for it.

        Servers are closed in this method to allow a blocked trainer to stop waiting for data,
        but the metric recorder is closed at the end of the run loop to allow for logging of final metrics.
        """
        self.stopping = True
        for server in self.replay_servers:
            server.close()

    @ray.method
    def get_replay_addresses(self) -> list[str]:
        """Returns one address per echo server."""
        ip = ray.util.get_node_ip_address()
        return [f"{ip}:{server.port}" for server in self.replay_servers]
