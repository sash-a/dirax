"""The learner's loop: pull a batch, update on it, publish the parameters, say what happened.

Everything a Trainer holds is real here except the two collaborators that are another process on
a run: replay, scripted so a test can say which batch arrived under which Version, and the
checkpointer, which keeps what it was posted rather than writing it. The `DataParallelUpdateRule`
is the real one, over a rule small enough that a wrong batch is a wrong number rather than a
slightly different loss; the `ParamStore` is the same in-process Store a Ray-placed one holds
rather than reimplements; and the recorder is the far side of the run's one collector.

The rule folds each batch's mean into a single parameter a decimal place at a time, so the state is
a number that says which batches reached it, in what order — ``1``, ``2`` and ``3`` arriving in
order leave ``123``. A batch delivered twice, dropped, or applied out of order is a different
number rather than a plausible one.

What is not here is anything about how a batch got to the learner or what the update means. Both
have tests of their own; a Trainer is the seam between them, and the seam is what breaks: a batch
built over a different sharding than the update was compiled against, a version subtracted from
the wrong side, a replay server the driver never stopped, a final state the run never wrote.
"""

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import Recorded, replicated, settled

from dirax.checkpointing.checkpointer import Config, NamedTupleLayout, OrbaxCheckpointer
from dirax.checkpointing.resumer import OrbaxResumer, Progress
from dirax.distributed.components.trainer import Trainer
from dirax.distributed.components.update_rule import DataParallelUpdateRule
from dirax.metrics.collector import WindowedRecorder
from dirax.params.params import ParamStore
from dirax.types import Metrics, Params, PRNGKey, TrainerBatch, VersionedParams
from dirax.utils.duration import Duration, EveryTicks

AXIS = "devices"
ROWS = 4
"""Rollouts in a batch. Divisible by any device count the suite runs on, so a shard is whole."""

MEANS = [1.0, 2.0, 3.0]
"""One per batch, and one decimal place each: the state after all three is ``123``."""

ACTED_UNDER = [[0.0, 0.0], [1.0, 2.0], [0.0, 4.0]]
"""The Versions each batch's rollouts were acted under. Deliberately uneven, so a staleness that
took the first entry, or the trainer's own Version, is not accidentally the same number."""

STALENESS = [2.0, 1.5, 2.0]
"""``publish`` hands back the Version it just assigned. The driver seeded the Store at zero and the
Trainer published what it started from, so the update that consumes batch ``i`` produces ``i + 2``."""

DEPTH = [11, 22, 33]
"""A replay health number that differs per batch, so a learner logging a stale one is visible."""

TIMED = {
    "traj_wait_time",
    "update_dispatch_time",
    "param_publish_time",
    "checkpointing_time",
    "learned_steps_per_second",
}
PORT = 40000

NEVER_FILLS = EveryTicks(1000)
"""A window wider than any run here, so what a test reads back is what closing flushed."""

TIMESTEPS_PER_DEVICE = 7
"""Transitions one device's share of a batch was rolled out over. Unlike any device count the suite
runs on, so a run's timestep that counted one device's rather than every device's is a wrong
number rather than the same one."""

COLLECTION = "params"
"""Flax nests every parameter under the collection it belongs to, and so does `Params`."""

SEEN = "seen"
"""The parameter the rule folds each batch into. `Params` is a nest of mappings to the type system,
so `folded` reads it back as the single number it is."""

SHAPED = "shaped"
AWKWARD = (3, 5)
"""A second parameter, shaped the way a layer's would be and owing the mesh nothing — three rows,
and never three devices. A state of scalars alone cannot tell replicating from failing to place at
all, because a rank-0 leaf has no axis anyone could have split."""


class State(NamedTuple):
    """The whole state is built under the placing `jit`, so the optimiser's own arrays and the key
    ride with the parameters and have to land replicated alongside them. Nothing here reads them;
    they are here because they are what a real state carries through that call."""

    params: Params
    opt_state: optax.OptState
    key: PRNGKey


def initial_params() -> Params:
    """The state a run starts from, held apart from the rule so the Store can be seeded with the
    same numbers the Trainer is about to publish."""
    return {COLLECTION: {SEEN: jnp.float32(0.0), SHAPED: jnp.zeros(AWKWARD, jnp.float32)}}


@dataclass(frozen=True)
class Decimals:
    """Shifts the parameter a place and adds the batch's mean, so order and arrival are both read
    off the one number. The mean is taken over the whole mesh, which is the update rule's job to
    make possible and not this rule's to check."""

    def init(self, key: PRNGKey) -> State:
        """An optimiser state this rule never reads, because what a Trainer does with a state is
        place the whole of it and a state of parameters alone would not show that."""
        params = initial_params()
        return State(params, optax.adam(1e-3).init(params), key)

    def update(self, state: State, trajectory: jax.Array) -> tuple[State, Metrics]:
        mean = jax.lax.pmean(jnp.mean(trajectory), AXIS)
        held = state.params[COLLECTION]
        folded = cast(jax.Array, held[SEEN]) * 10 + mean
        shaped = cast(jax.Array, held[SHAPED]) + mean
        return state._replace(params={COLLECTION: {SEEN: folded, SHAPED: shaped}}), {"batch_mean": mean}

    def isvalid(self) -> bool:
        return True


@dataclass
class Stopping:
    """An echo server as a Trainer holds one: a port to advertise, and a close to be called."""

    port: int
    closed: bool = False

    def close(self) -> None:
        self.closed = True


class Save(NamedTuple):
    """What a Trainer posted to be written, which is the whole of what it decides about a checkpoint."""

    step: int
    state: State
    metadata: Config | None
    force: bool


@dataclass
class Posted:
    """The checkpointer as a Trainer holds one: saves are posted and forgotten, ``wait`` drains them.

    Standing in for `dirax.distributed.components.checkpointer.RayCheckpointer`, whose store is an
    actor writing to disk on the far side of a Ray call. Which step a state was filed under and what
    the run was said to have reached by then are only readable from this end; whether the interval
    admitted the step is the checkpointer's own to decide and is tested where it lives.
    """

    saves: list[Save] = field(default_factory=list)
    waits: int = 0

    def save(
        self,
        step: int,
        state: State,
        metrics: Metrics | None = None,
        *,
        metadata: Config | None = None,
        force: bool = False,
    ) -> None:
        self.saves.append(Save(step, state, metadata, force))

    def wait(self) -> None:
        self.waits += 1

    @property
    def during(self) -> list[Save]:
        """The saves the loop posted, held apart from the one a run is forced to end on."""
        return [save for save in self.saves if not save.force]


@dataclass
class Scripted:
    """Replay as a Trainer uses it: somewhere to get servers from, and batches to hand back.

    Standing in for `dirax.distributed.components.echo.ReplayServer` is what lets a test say which
    batch arrived under which Version. That it can stand in at all, holding none of echo, is the
    case `ReplayServer`'s own TODO makes for its being a protocol.
    """

    batches: list[TrainerBatch[Any]]
    built: list[Stopping] = field(default_factory=list)
    shardings: list[jax.NamedSharding] = field(default_factory=list)

    def servers(self, devices: list[jax.Device]) -> list[Stopping]:
        self.built = [Stopping(PORT + index) for index in range(len(devices))]
        return self.built

    def dataset(self, servers: list[Stopping], sharding: jax.NamedSharding) -> Any:
        self.shardings.append(sharding)
        return iter(self.batches)


class Bail(Exception):
    """What replay raises when a test wants a Trainer to come apart mid-run."""


def failing() -> Any:
    raise Bail("replay")
    yield


@dataclass
class Starved:
    """Replay that hands back its batches and then waits for a batch no Actor is left to send.

    Ends the way an echo iterator does when its server is closed under it: it stops iterating.
    """

    batches: list[TrainerBatch[Any]]
    built: list[Stopping] = field(default_factory=list)
    handed: int = 0

    def servers(self, devices: list[jax.Device]) -> list[Stopping]:
        self.built = [Stopping(PORT + index) for index in range(len(devices))]
        return self.built

    def dataset(self, servers: list[Stopping], sharding: jax.NamedSharding) -> Any:
        def feed() -> Any:
            for batch in self.batches:
                self.handed += 1
                yield batch
            while not servers[0].closed:
                time.sleep(0.01)

        return feed()


class InProcess(Protocol):
    """A Trainer as a test holds one, which is not the view `ray.method` gives its methods.

    That decorator leaves the function alone and declares the attribute to be the handle a placed
    Component is reached through, which is what makes ``trainer.run.remote()`` check against an
    `ActorProxy` and what makes calling one here look like calling a handle. Naming the surface a
    test uses says so once instead of at every call.
    """

    state: State
    dataset: Any

    def run(self) -> None: ...
    def close(self) -> None: ...
    def get_replay_addresses(self) -> list[str]: ...


@dataclass
class Wired:
    """One Trainer and everything it was built over, which is where the assertions are."""

    trainer: InProcess
    replay: Scripted | Starved
    store: ParamStore
    checkpointer: Posted
    collected: Recorded
    """Where the records land, held apart from the recorder because a window may sit between."""


def batches(health: list[Any] | None = None) -> list[TrainerBatch[Any]]:
    """A batch is a flat array here rather than a Trajectory: what a Trainer does with one is place
    it and hand it to the update, and neither of those reads a field of it."""
    depths = DEPTH if health is None else health
    return [
        TrainerBatch[Any](
            np.full(ROWS, mean, np.float32),
            np.array(versions, np.float32),
            {"replay_queue_depth_max": depth},
        )
        for mean, versions, depth in zip(MEANS, ACTED_UNDER, depths, strict=True)
    ]


def write_checkpoint(directory: Path, params: Params, update: int) -> None:
    """A real checkpoint on disk, so the resume reads what a run would have written."""
    saver = OrbaxCheckpointer(directory, NamedTupleLayout(State), keep_latest=10)
    state = State(params, optax.adam(1e-3).init(params), jax.random.key(9))
    timestep = TIMESTEPS_PER_DEVICE * jax.local_device_count() * update
    saver.save(update, state, metadata=Progress(update, timestep).to_metadata(), force=True)
    saver.close()


def build(
    feed: list[TrainerBatch[Any]] | None = None,
    window: Duration | None = None,
    starved: bool = False,
    updates: int | None = None,
    resumer: OrbaxResumer[State] | None = None,
) -> Wired:
    """The Store is seeded here so the Version the Trainer's opening publish lands on is stated.
    A run's store starts empty and the Learner's own publish is its first entry; a `ParamStore`
    cannot hold nothing, so this stands in at the Version before it.

    ``window`` puts a real `WindowedRecorder` between the Trainer and where the records land, which
    is the chain a run builds; None leaves the Trainer recording straight into it.
    """
    store = ParamStore(VersionedParams(initial_params(), 0))
    held = batches() if updates is not None else batches()[:1]
    replay = Starved(held) if starved else Scripted(batches() if feed is None else feed)
    num_updates = updates or (len(MEANS) if starved else len(replay.batches))
    collected = Recorded()
    recorder = WindowedRecorder(collected, window) if window is not None else collected
    rule = DataParallelUpdateRule(Decimals(), AXIS)
    checkpointer = Posted()
    trainer = Trainer(
        num_updates,
        TIMESTEPS_PER_DEVICE,
        jax.random.key(3),
        rule,
        replay,  # ty: ignore[invalid-argument-type]
        store,
        recorder,
        checkpointer,  # ty: ignore[invalid-argument-type]
        resumer=resumer,
    )
    return Wired(cast(InProcess, trainer), replay, store, checkpointer, collected)


def folded(params: Params) -> float:
    return float(cast(jax.Array, params[COLLECTION][SEEN]))


def recorded(wired: Wired) -> list[dict[str, Any]]:
    return [metrics for metrics, _ in wired.collected.records]


def test_a_trainer_publishes_what_it_starts_from_before_it_takes_a_single_batch() -> None:
    """Actors act under whatever the Store holds, and what a Trainer starts from is not always what
    the driver seeded — a resumed run starts from a checkpoint. Publishing it up front is what makes
    the Store's contents the learner's own state rather than the driver's guess at it."""
    wired = build()

    assert wired.store.get(block=False).version == 1
    assert folded(wired.trainer.state.params) == 0.0


def test_a_learner_folds_in_every_batch_it_is_given_in_the_order_they_arrive() -> None:
    """One decimal place per batch: means of 1, 2 and 3 in order leave 123. A batch consumed twice,
    skipped, or reordered against its Version is a number that is not that."""
    wired = build()

    wired.trainer.run()

    assert folded(wired.trainer.state.params) == pytest.approx(123.0)


def test_every_update_publishes_the_parameters_it_produced() -> None:
    """An unpublished update is one no actor will ever act under, and the run's staleness grows
    without anything reporting that it has."""
    wired = build()

    wired.trainer.run()

    published = wired.store.get(block=False)
    assert published.version == 1 + len(MEANS)
    assert folded(published.value) == pytest.approx(123.0)


def test_staleness_is_how_far_behind_the_parameters_a_batch_produced_its_rollouts_were_acted_under() -> None:
    """The one number that says whether the run is still on-policy enough for a clipped ratio to
    mean anything. It is a difference across three processes, so the sign and which Version is on
    which side of it are both easy to get wrong and impossible to spot on a chart."""
    wired = build()

    wired.trainer.run()

    assert [float(metrics["staleness"]) for metrics in recorded(wired)] == STALENESS


def test_a_learners_record_carries_the_health_of_the_batch_it_consumed_beside_its_own_metrics() -> None:
    """Replay health, the update's metrics, staleness and where the loop spent its time all leave in
    one record, so all four are stamped with the same moment in the run."""
    wired = build()

    wired.trainer.run()

    expected = sorted({"replay_queue_depth_max", "batch_mean", "staleness", *TIMED})
    assert wired.collected.keys == [expected] * len(MEANS)
    assert [metrics["replay_queue_depth_max"] for metrics in recorded(wired)] == DEPTH


def test_a_learner_advances_no_step_of_its_own() -> None:
    """Cumulative transitions is the run's only x-axis and only Actors produce them, so a learner's
    metrics are stamped with where the run had got to rather than with a count of its own updates
    (ADR-0005). A learner that passed its update count would drive the clock backwards against the
    actors' and land every loss curve somewhere no return curve is."""
    wired = build()

    wired.trainer.run()

    assert wired.collected.transitions == [0] * len(MEANS)


def test_every_update_posts_the_state_it_produced_to_be_written() -> None:
    """A run that only wrote at the end is a run whose crash costs every update it had done. Which
    of these reach the disk is the checkpointer's interval to decide; a step never posted cannot."""
    wired = build()

    wired.trainer.run()

    assert [save.step for save in wired.checkpointer.during] == list(range(1, len(MEANS) + 1))
    assert [folded(save.state.params) for save in wired.checkpointer.during] == pytest.approx([1.0, 12.0, 123.0])


def test_a_run_forces_its_last_state_out_and_waits_for_the_writes_to_land() -> None:
    """The final state is the one a resume or an eval reads, and the interval will not have admitted
    the step a run happened to stop on. Posted saves land in another process, so a run that returned
    before they did leaves nothing but whichever earlier step the interval let through."""
    wired = build()

    wired.trainer.run()

    final = wired.checkpointer.saves[-1]
    assert final.force and folded(final.state.params) == pytest.approx(123.0)
    assert wired.checkpointer.waits == 1


def test_a_checkpoints_timestep_counts_what_every_device_collected_and_not_one_of_them() -> None:
    """What a checkpoint says the run had reached is read against the actors' cumulative transitions
    (ADR-0005), and a learner is told one device's share of a batch. There is a replay server per
    device, so the share and the whole are the same number on the single device a configuration will
    have been written on, and a resume from a run trained on more of them lands short."""
    wired = build()

    wired.trainer.run()

    per_update = TIMESTEPS_PER_DEVICE * jax.local_device_count()
    reached = [cast(Config, save.metadata)["timestep"] for save in wired.checkpointer.during]
    assert reached == [per_update * (i + 1) for i in range(len(MEANS))]


def test_the_state_a_learner_starts_from_is_replicated_onto_every_device() -> None:
    """``out_shardings`` on the builder is what puts a whole copy of the model on each device, and
    the update is compiled expecting exactly that. A state left where it was built is a transfer per
    step, and it is the case worth naming: it reads as fully replicated to its own sharding, so only
    the count of devices holding a copy tells the two apart.

    The whole state, not its parameters: that is what the builder returns, and the optimiser's
    moments are the larger half of it."""
    wired = build()

    assert replicated(wired.trainer.state, over=jax.local_device_count())


def test_the_state_a_learner_carries_forward_is_still_replicated_after_an_update() -> None:
    """Every device has to leave an update agreeing about the model, or which shard answered decides
    what an actor acts under."""
    wired = build()

    wired.trainer.run()

    assert replicated(wired.trainer.state, over=jax.local_device_count())


def test_one_replay_server_is_started_for_each_device_in_the_learners_mesh() -> None:
    """Each device pulls its own sub-batch, so the servers and the mesh are the same width or a
    device goes unfed."""
    wired = build()

    assert len(wired.replay.built) == jax.local_device_count()


def test_the_dataset_is_built_over_the_very_sharding_the_update_was_compiled_against() -> None:
    """The batch arrives already placed. Assembled against a different sharding than the update's
    ``in_spec`` it would be resharded on the way in at best, and land wrong at worst."""
    wired = build()

    _, _, data_sharding = DataParallelUpdateRule(Decimals(), AXIS).shardings()
    assert isinstance(wired.replay, Scripted)
    assert wired.replay.shardings == [data_sharding]


def test_close_stops_every_replay_server_and_leaves_the_recorder_to_run() -> None:
    """Called once every Actor has stopped and never before: the drainer threads behind these
    servers are what acknowledge an Actor's in-flight sends, and an Actor blocked in ``send`` is
    waiting on an acknowledgement rather than on anything it can be told to abandon. The recorder
    is ``run``'s to release, because a caller here is on another thread and would close it under an
    update still recording."""
    wired = build()

    wired.trainer.close()

    assert all(server.closed for server in wired.replay.built)
    assert wired.collected.closes == 0


def test_a_run_that_has_left_its_loop_has_let_go_of_the_recorder() -> None:
    wired = build()

    wired.trainer.run()

    assert wired.collected.closes == 1


def test_a_run_that_raises_still_lets_go_of_the_recorder_and_is_not_swallowed() -> None:
    wired = build()
    wired.trainer.dataset = failing()

    with pytest.raises(Bail):
        wired.trainer.run()

    assert wired.collected.closes == 1


def test_a_window_that_never_filled_still_reaches_the_collector_when_the_run_ends() -> None:
    """A learner records once an update, and a run that stops mid-window would otherwise lose every
    metric since the last flush — including the ones from the update it stopped on."""
    wired = build(window=NEVER_FILLS)

    wired.trainer.run()

    assert len(wired.collected.records) == 2  # the first record goes straight through, then the flush
    held = wired.collected.records[-1][0]
    assert float(np.asarray(held["staleness/mean"])) == pytest.approx(np.mean(STALENESS[1:]))


def test_a_metric_that_arrives_as_a_list_is_folded_like_any_other() -> None:
    """A learner forwards whatever the batch carried without meaning it first, and a replay metric
    sampled per buffer arrives as a list rather than a scalar. The window folds every value in it,
    so what reaches the backend is one number either way."""
    wired = build(feed=batches([[1.0, 2.0, 3.0]] * len(MEANS)), window=NEVER_FILLS)

    wired.trainer.run()

    held = wired.collected.records[-1][0]
    assert float(np.asarray(held["replay_queue_depth_max/mean"])) == pytest.approx(2.0)


def test_the_replay_addresses_name_one_port_per_server() -> None:
    """The one thing an Actor needs off the Trainer, and it cannot be known before the servers bind."""
    wired = build()

    ports = [address.rsplit(":", 1)[1] for address in wired.trainer.get_replay_addresses()]

    assert ports == [str(server.port) for server in wired.replay.built]


def test_a_trainer_closed_from_another_thread_leaves_a_loop_waiting_on_replay_and_lands_its_checkpoint() -> None:
    """The shape a real teardown has: the Actors are gone, so the batch the loop is waiting on is
    never coming and no flag will be read. Closing the servers is what ends the wait, and the run
    still owes the store its final state."""
    wired = build(starved=True)
    running = threading.Thread(target=wired.trainer.run, name="trainer-run")
    running.start()

    settled(lambda: len(wired.checkpointer.during) == 1)
    wired.trainer.close()
    running.join(timeout=5.0)

    assert not running.is_alive()
    assert len(wired.checkpointer.during) == 1
    assert [save.force for save in wired.checkpointer.saves] == [False, True]
    final = wired.checkpointer.saves[-1]
    assert final.step == 1  # what it got through, and not the 3 it was asked for
    assert final.metadata == {"timestep": TIMESTEPS_PER_DEVICE * jax.local_device_count(), "update": 1}
    assert wired.checkpointer.waits == 1
    assert all(server.closed for server in wired.replay.built)


def test_a_trainer_closed_before_it_starts_takes_no_batch_and_still_lands_its_checkpoint() -> None:
    wired = build()

    wired.trainer.close()
    wired.trainer.run()

    assert recorded(wired) == []
    assert [save.force for save in wired.checkpointer.saves] == [True]
    assert wired.checkpointer.waits == 1
    final = wired.checkpointer.saves[-1]
    assert final.step == 0
    assert final.metadata == {"timestep": 0, "update": 0}


def test_what_actors_send_after_the_last_update_is_still_read_so_their_sends_are_acknowledged() -> None:
    """A send blocked on a full replay waits for an ack that no stop flag can interrupt, so a run
    that has trained all it will has to keep taking batches and dropping them until it is closed.
    ``run`` itself still returns when training is done, which is what the driver waits on."""
    wired = build(starved=True, updates=1)
    replay = wired.replay
    assert isinstance(replay, Starved)

    wired.trainer.run()
    settled(lambda: replay.handed == len(MEANS))

    assert replay.handed == len(MEANS)
    assert wired.collected.closes == 1
    wired.trainer.close()


def test_replay_closing_under_a_trainer_that_was_not_asked_to_stop_is_an_error() -> None:
    """Closing the servers is how a waiting loop is told to stop, and only ``close`` does it. Any
    other end to the data is a replay that died, and a run that carried on to a final checkpoint
    would report success for it."""
    wired = build(starved=True)
    wired.replay.built[0].closed = True

    with pytest.raises(RuntimeError, match="had not been asked to stop"):
        wired.trainer.run()

    assert wired.collected.closes == 1


SAVED_UPDATE = 1
SAVED_SHAPED = np.random.default_rng(0).normal(size=AWKWARD).astype(np.float32)
"""Weights no fresh start would produce, so a learner that began from anything else cannot match."""


def saved_params() -> Params:
    return {COLLECTION: {SEEN: jnp.float32(123.0), SHAPED: jnp.asarray(SAVED_SHAPED)}}


def test_a_resumed_learner_starts_from_the_checkpointed_weights_and_publishes_them_before_any_batch(
    tmp_path: Path,
) -> None:
    """The point of a resume is that the run carries on from the weights it saved. The Store is what
    actors act under, so the checkpointed weights have to be what it holds before the first update."""
    write_checkpoint(tmp_path / "run", saved_params(), update=SAVED_UPDATE)

    wired = build(resumer=OrbaxResumer(tmp_path / "run", NamedTupleLayout(State)))

    assert folded(wired.trainer.state.params) == pytest.approx(123.0)
    assert np.array_equal(np.asarray(wired.trainer.state.params[COLLECTION][SHAPED]), SAVED_SHAPED)
    published = wired.store.get(block=False)
    assert folded(published.value) == pytest.approx(123.0)
    assert np.array_equal(np.asarray(published.value[COLLECTION][SHAPED]), SAVED_SHAPED)


def test_a_resumed_run_applies_only_the_updates_it_has_left_on_top_of_the_checkpointed_weights(tmp_path: Path) -> None:
    """Three batches with one update already done leave two to take, which are the first two (means 1
    and 2) applied to 123: ``1231`` then ``12312``. The run resumes at the step the checkpoint names
    and reports the timestep it was at to the recorder."""
    write_checkpoint(tmp_path / "run", saved_params(), update=SAVED_UPDATE)
    wired = build(resumer=OrbaxResumer(tmp_path / "run", NamedTupleLayout(State)))

    wired.trainer.run()

    assert folded(wired.trainer.state.params) == pytest.approx(12312.0)
    assert [save.step for save in wired.checkpointer.during] == [2, 3]
    assert wired.collected.steps == [TIMESTEPS_PER_DEVICE * jax.local_device_count() * SAVED_UPDATE]


def test_a_resumed_learner_holds_its_state_placed_on_the_mesh_the_update_was_compiled_for(tmp_path: Path) -> None:
    """A restore that does not name a placement lands on one device, and the update then reshards its
    state on every step or fails. A fresh start is placed by its builder, so the resumed one has to be
    placed the same way: every leaf a NamedSharding, and a whole copy on each device."""
    write_checkpoint(tmp_path / "run", saved_params(), update=SAVED_UPDATE)

    wired = build(resumer=OrbaxResumer(tmp_path / "run", NamedTupleLayout(State)))

    leaves = jax.tree.leaves(wired.trainer.state)
    assert all(isinstance(leaf.sharding, jax.NamedSharding) for leaf in leaves)
    assert replicated(wired.trainer.state, over=jax.local_device_count())


def test_a_resume_at_an_earlier_step_starts_from_that_steps_weights_and_progress_not_the_latest_checkpoints(
    tmp_path: Path,
) -> None:
    """A run asked to resume from step 1 has to take its weights and its progress from step 1, even though
    step 2 is the latest. Taking progress from the latest would start the count at 2 over step 1's weights."""
    earlier = {COLLECTION: {SEEN: jnp.float32(5.0), SHAPED: jnp.zeros(AWKWARD, jnp.float32)}}
    write_checkpoint(tmp_path / "run", earlier, update=1)
    write_checkpoint(tmp_path / "run", saved_params(), update=2)

    wired = build(resumer=OrbaxResumer(tmp_path / "run", NamedTupleLayout(State), step=1))
    assert folded(wired.trainer.state.params) == pytest.approx(5.0)
    assert wired.collected.steps == [TIMESTEPS_PER_DEVICE * jax.local_device_count() * 1]

    wired.trainer.run()

    # One update is already done, so the run takes the first two batches (means 1 and 2): 5 -> 51 -> 512.
    assert folded(wired.trainer.state.params) == pytest.approx(512.0)
    assert [save.step for save in wired.checkpointer.during] == [2, 3]
