"""Doubles for a real `Actor` to be built from inside a worker, and a reader of the param store.

In their own module because a worker imports them, and files because the worker is another process.
"""

import time
import uuid
from pathlib import Path

from dirax.distributed.components.params import RayParamSource

POLL = 0.01


def lines(path: Path) -> int:
    return len(path.read_text().splitlines()) if path.exists() else 0


class FileRoller:
    """A Roller that writes a line per rollout and leaves a marker when released."""

    num_transitions = 4

    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=True)

    def rollout(self) -> tuple[int, dict[str, float]]:
        with (self.directory / "rollouts").open("a") as file:
            file.write("rollout\n")
        time.sleep(0.005)
        return lines(self.directory / "rollouts"), {"episode_return": 1.0}

    def close(self) -> None:
        (self.directory / "roller.closed").touch()


class FileClient:
    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)

    def send(self, trajectory: int) -> None:
        with (self.directory / "sent").open("a") as file:
            file.write(f"{trajectory}\n")

    def close(self) -> None:
        (self.directory / "client.closed").touch()


class FileRecorder:
    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)

    def record(self, metrics: dict, num_transitions: int = 0) -> None:
        with (self.directory / "records").open("a") as file:
            file.write(f"{num_transitions}\n")

    def record_artifact(self, path: Path, directory: str | None = None) -> None: ...

    def set_step(self, step: int) -> None: ...

    def close(self) -> None:
        (self.directory / "recorder.closed").touch()


class Reader:
    """A reader of the param store as an Actor holds one, rebuilt from scratch when it restarts."""

    def __init__(self, store: object, reader_id: int) -> None:
        self.source = RayParamSource(store, reader_id)  # ty: ignore[invalid-argument-type]
        self.instance = uuid.uuid4().hex

    def read(self, timeout: float) -> int | None:
        """The Version of the next publish it is woken for, or None if none came."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            held = self.source.get(block=False)
            if held is not None:
                return held.version
            time.sleep(POLL)
        return None

    def ping(self) -> str:
        return self.instance
