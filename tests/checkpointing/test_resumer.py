"""The resumer against real orbax on a real directory.

A resume is only as good as what it reads back: the step it picks, the progress filed with that step,
and the placement the state lands on. Those are checked against a directory a learner would have
written, so the tests write checkpoints and resume from them rather than faking the checkpointer.
"""

from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import numpy as np
import pytest
from etils import epath

from dirax.checkpointing.checkpointer import NamedTupleLayout, OrbaxCheckpointer
from dirax.checkpointing.resumer import OrbaxResumer, Progress
from dirax.types import Params


class Recorded(NamedTuple):
    """The shape of a real update state: params, something bulkier beside them, and a key."""

    params: Params
    opt_state: Mapping[str, Any]
    key: Any


LAYOUT = NamedTupleLayout(Recorded)


def params(value: float) -> dict[str, dict[str, np.ndarray]]:
    return {"dense": {"w": np.full((2,), value, dtype=np.float32)}}


def state(value: float) -> Recorded:
    return Recorded(params(value), {"mu": np.full((3,), value, np.float32)}, np.asarray(value, np.float32))


def shapes(value: float = 0) -> Recorded:
    """What a resume passes in: a state of shapes, standing in for the one on disk."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), state(value))


def write_run(directory: epath.Path, steps: dict[int, tuple[float, Progress]]) -> None:
    """A run's checkpoints, each filed with the progress it had reached, as a learner writes them."""
    with OrbaxCheckpointer(directory, LAYOUT, keep_latest=len(steps)) as checkpointer:
        for step, (value, progress) in steps.items():
            checkpointer.save(step, state(value), metadata=progress.to_metadata(), force=True)
        checkpointer.wait()


def test_a_resume_reads_the_latest_step_and_the_progress_filed_with_that_same_step(tmp_path: epath.Path) -> None:
    write_run(tmp_path, {1: (1.0, Progress(1, 10)), 2: (2.0, Progress(2, 20))})

    resumed = OrbaxResumer(tmp_path, LAYOUT).restore(shapes())

    assert float(resumed.state.params["dense"]["w"][0]) == 2.0
    assert resumed.progress == Progress(2, 20)


def test_a_resume_at_a_named_step_reads_that_step_and_its_progress_and_not_the_latest(tmp_path: epath.Path) -> None:
    write_run(tmp_path, {1: (1.0, Progress(1, 10)), 2: (2.0, Progress(2, 20))})

    resumed = OrbaxResumer(tmp_path, LAYOUT, step=1).restore(shapes())

    assert float(resumed.state.params["dense"]["w"][0]) == 1.0
    assert resumed.progress == Progress(1, 10)


def test_a_resume_with_nothing_on_disk_is_refused_rather_than_resuming_from_nothing(tmp_path: epath.Path) -> None:
    with pytest.raises(ValueError, match="No checkpoint to resume from"):
        OrbaxResumer(tmp_path, LAYOUT).restore(shapes())


def test_a_resume_is_placed_on_the_sharding_its_shapes_name(tmp_path: epath.Path) -> None:
    """A restore onto shapes with no sharding lands on one device; the shapes are what place it."""
    write_run(tmp_path, {1: (1.0, Progress(1, 10))})
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("devices",))
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    abstract = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=placed), state(0))

    resumed = OrbaxResumer(tmp_path, LAYOUT).restore(abstract)

    assert all(isinstance(leaf.sharding, jax.sharding.NamedSharding) for leaf in jax.tree.leaves(resumed.state))
