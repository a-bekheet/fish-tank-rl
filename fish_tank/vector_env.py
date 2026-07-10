from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .config import EnvironmentConfig
from .environment import FishTankEnvironment
from .schema import StepResult


@dataclass(slots=True)
class BatchedStepResult:
    prey_observations: NDArray[np.float32]
    predator_observations: NDArray[np.float32]
    prey_rewards: NDArray[np.float32]
    predator_rewards: NDArray[np.float32]
    prey_alive: NDArray[np.bool_]
    predator_alive: NDArray[np.bool_]
    prey_died: NDArray[np.bool_]
    predator_died: NDArray[np.bool_]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    info: list[dict[str, int | float | str]]


def stack_results(results: Sequence[StepResult]) -> BatchedStepResult:
    if not results:
        raise ValueError("at least one environment result is required")
    return BatchedStepResult(
        prey_observations=np.stack([result.prey_observations for result in results]),
        predator_observations=np.stack([result.predator_observations for result in results]),
        prey_rewards=np.stack([result.prey_rewards for result in results]),
        predator_rewards=np.stack([result.predator_rewards for result in results]),
        prey_alive=np.stack([result.prey_alive for result in results]),
        predator_alive=np.stack([result.predator_alive for result in results]),
        prey_died=np.stack([result.prey_died for result in results]),
        predator_died=np.stack([result.predator_died for result in results]),
        terminated=np.asarray([result.terminated for result in results], dtype=np.bool_),
        truncated=np.asarray([result.truncated for result in results], dtype=np.bool_),
        info=[dict(result.info) for result in results],
    )


class SerialVectorEnvironment:
    """Reference vector environment useful for debugging and small batches."""

    def __init__(self, configs: Sequence[EnvironmentConfig]):
        if not configs:
            raise ValueError("at least one environment config is required")
        self.environments = [FishTankEnvironment(config) for config in configs]
        self.num_environments = len(self.environments)

    def reset(self, seeds: Sequence[int | None] | None = None) -> BatchedStepResult:
        seeds = self._seeds(seeds)
        return stack_results(
            [environment.reset(seed=seed) for environment, seed in zip(self.environments, seeds, strict=True)]
        )

    def step(
        self,
        prey_actions: NDArray[np.float32],
        predator_actions: NDArray[np.float32],
    ) -> BatchedStepResult:
        self._validate_batch(prey_actions, predator_actions)
        return stack_results(
            [
                environment.step(prey_actions[index], predator_actions[index])
                for index, environment in enumerate(self.environments)
            ]
        )

    def reset_at(self, indexes: Iterable[int], seeds: Sequence[int | None] | None = None) -> dict[int, StepResult]:
        selected = list(indexes)
        reset_seeds = [None] * len(selected) if seeds is None else list(seeds)
        if len(reset_seeds) != len(selected):
            raise ValueError("reset seeds must match selected environment count")
        return {
            index: self.environments[index].reset(seed=seed)
            for index, seed in zip(selected, reset_seeds, strict=True)
        }

    def close(self) -> None:
        return None

    def _seeds(self, seeds: Sequence[int | None] | None) -> list[int | None]:
        values = [None] * self.num_environments if seeds is None else list(seeds)
        if len(values) != self.num_environments:
            raise ValueError("seed count must match environment count")
        return values

    def _validate_batch(self, prey: NDArray[np.float32], predators: NDArray[np.float32]) -> None:
        if prey.shape[0] != self.num_environments or predators.shape[0] != self.num_environments:
            raise ValueError("action batch first dimension must match environment count")


def _worker(connection: Connection, config: EnvironmentConfig) -> None:
    environment = FishTankEnvironment(config)
    try:
        while True:
            command, payload = connection.recv()
            if command == "reset":
                connection.send(environment.reset(seed=payload))
            elif command == "step":
                prey_actions, predator_actions = payload
                connection.send(environment.step(prey_actions, predator_actions))
            elif command == "close":
                break
            else:
                raise ValueError(f"unknown worker command: {command}")
    finally:
        connection.close()


class ProcessVectorEnvironment:
    """Persistent process-per-environment runner for parallel headless rollouts."""

    def __init__(self, configs: Sequence[EnvironmentConfig], *, start_method: str = "spawn"):
        if not configs:
            raise ValueError("at least one environment config is required")
        context = mp.get_context(start_method)
        self.connections: list[Connection] = []
        self.processes: list[mp.Process] = []
        self.num_environments = len(configs)
        self.closed = False
        for config in configs:
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(child, config), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def reset(self, seeds: Sequence[int | None] | None = None) -> BatchedStepResult:
        values = [None] * self.num_environments if seeds is None else list(seeds)
        if len(values) != self.num_environments:
            raise ValueError("seed count must match environment count")
        for connection, seed in zip(self.connections, values, strict=True):
            connection.send(("reset", seed))
        return stack_results([connection.recv() for connection in self.connections])

    def step(
        self,
        prey_actions: NDArray[np.float32],
        predator_actions: NDArray[np.float32],
    ) -> BatchedStepResult:
        if prey_actions.shape[0] != self.num_environments or predator_actions.shape[0] != self.num_environments:
            raise ValueError("action batch first dimension must match environment count")
        for index, connection in enumerate(self.connections):
            connection.send(("step", (prey_actions[index], predator_actions[index])))
        return stack_results([connection.recv() for connection in self.connections])

    def reset_at(self, indexes: Iterable[int], seeds: Sequence[int | None] | None = None) -> dict[int, StepResult]:
        selected = list(indexes)
        reset_seeds = [None] * len(selected) if seeds is None else list(seeds)
        if len(reset_seeds) != len(selected):
            raise ValueError("reset seeds must match selected environment count")
        for index, seed in zip(selected, reset_seeds, strict=True):
            self.connections[index].send(("reset", seed))
        return {index: self.connections[index].recv() for index in selected}

    def close(self) -> None:
        if self.closed:
            return
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for connection in self.connections:
            connection.close()
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
        self.closed = True

    def __enter__(self) -> ProcessVectorEnvironment:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
