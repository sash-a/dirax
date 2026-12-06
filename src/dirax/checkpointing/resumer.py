# The resume specific half of checkpointing.
# A checkpointer can still load and resume, but this allows for loading from a different directory than the save directory.
# Useful when starting a new run from a checkpoint or you do not want to overwrite the existing checkpoint.
# If you want resume a run and save to the same directory (i.e recovering from a crash) then pass the same directory to the Resumer and Checkpointer.

from dataclasses import dataclass
from typing import Protocol

from etils import epath

from dirax.checkpointing.checkpointer import Config, OrbaxCheckpointer, StateLayout
from dirax.types import UpdateState


@dataclass(frozen=True)
class Progress:
    """How far a run had got when a checkpoint was written. Filed beside the checkpoint as its metadata."""

    update: int
    timestep: int

    def to_metadata(self) -> Config:
        return {"update": self.update, "timestep": self.timestep}

    @classmethod
    def from_metadata(cls, metadata: Config) -> "Progress":
        return cls(update=metadata["update"], timestep=metadata["timestep"])


@dataclass(frozen=True)
class Resumed[S: UpdateState]:
    """A run's state as a checkpoint held it, and how far that run had got."""

    state: S
    progress: Progress


class Resumer[S: UpdateState](Protocol):
    """Where a run resumes from. A resume only reads its checkpoint, so the run writes to a directory of its own."""

    @property
    def resume_at_checkpointed_step(self) -> bool: ...

    def restore(self, abstract: S) -> Resumed[S]:
        """Reads the checkpoint onto the placement ``abstract`` describes."""
        ...


@dataclass
class OrbaxResumer[S: UpdateState]:
    """Resumes from a directory written by an `OrbaxCheckpointer`."""

    directory: epath.PathLike
    layout: StateLayout[S]
    resume_at_checkpointed_step: bool = True
    step: int | None = None

    def restore(self, abstract: S) -> Resumed[S]:
        checkpointer = OrbaxCheckpointer(self.directory, self.layout)
        at = checkpointer.latest if self.step is None else self.step
        metadata = None if at is None else checkpointer.metadata(at)
        if at is None or metadata is None:
            raise ValueError(f"No checkpoint to resume from at step {self.step}")
        return Resumed(checkpointer.load(at, abstract), Progress.from_metadata(metadata))
