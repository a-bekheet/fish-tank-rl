from __future__ import annotations

import argparse
import math
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from websockets.asyncio.server import ServerConnection, serve

from .baselines import HeuristicPolicyPair
from .checkpoint_policy import InspectableCheckpointPolicyPair
from .config import CurriculumStage, EcologyConfig, EnvironmentConfig
from .environment import FishTankEnvironment
from .replay import ReplayTrajectory


class ViewerRuntime:
    """Real-time demonstration bridge; never used by headless training."""

    def __init__(
        self,
        config: EnvironmentConfig,
        *,
        send_hz: float = 20.0,
        policies: Any | None = None,
        policy_name: str = "heuristic",
    ):
        self.environment = FishTankEnvironment(config)
        self.policies = policies or HeuristicPolicyPair()
        self.policy_name = policy_name
        self.clients: set[ServerConnection] = set()
        self.paused = False
        self.selected_agent: tuple[str, int] | None = None
        self.send_interval = 1.0 / send_hz
        self._steps_since_frame = 0

    async def handle(self, websocket: ServerConnection) -> None:
        self.clients.add(websocket)
        await websocket.send(json.dumps(self._frame(), separators=(",", ":")))
        try:
            async for raw_message in websocket:
                await self.command(json.loads(raw_message))
        finally:
            self.clients.discard(websocket)

    async def command(self, message: dict[str, Any]) -> None:
        command = message.get("command")
        if command == "pause":
            self.paused = True
        elif command == "resume":
            self.paused = False
        elif command == "reset":
            self.environment = FishTankEnvironment(self._resolve_reset_config(message))
            self.environment.reset(seed=message.get("seed"))
            self.selected_agent = None
            self._reset_policy()
        elif command == "select":
            self.selected_agent = _selection_from_message(message)

    def _resolve_reset_config(self, message: dict[str, Any]) -> EnvironmentConfig:
        current = self.environment.config
        world_size = _coerce_positive_float(message.get("world_size"), "world_size")
        prey = _coerce_nonnegative_int(message.get("prey"), "prey")
        predators = _coerce_nonnegative_int(message.get("predators"), "predators")
        food = _coerce_nonnegative_int(message.get("food"), "food")
        if world_size is None and prey is None and predators is None and food is None:
            return current
        if world_size is None:
            world_size = current.world_size
        if prey is None:
            prey = current.population.prey
        if predators is None:
            predators = current.population.predators
        if food is None:
            food = current.population.food
        capacities = current.population
        if prey > capacities.max_prey or predators > capacities.max_predators or food > capacities.max_food:
            raise ValueError("population exceeds fixed viewer capacity")
        return replace(
            current,
            world_size=world_size,
            population=replace(
                current.population,
                prey=prey,
                predators=predators,
                food=food,
            ),
        )

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        next_step = loop.time()
        next_frame = loop.time()
        while True:
            now = loop.time()
            if not self.paused and now >= next_step:
                prey_actions, predator_actions = self.policies.act(self.environment)
                result = self.environment.step(prey_actions, predator_actions)
                self._mask_policy_state()
                # Continuous viewer mode is intentionally distinct from finite training episodes.
                if result.terminated or result.truncated:
                    self.environment.reset()
                    self._reset_policy()
                next_step += self.environment.config.delta_time
                if now - next_step > 0.25:
                    next_step = now
            if now >= next_frame:
                await self.broadcast()
                next_frame = now + self.send_interval
            await asyncio.sleep(max(0.0, min(next_step, next_frame) - loop.time()))

    async def broadcast(self) -> None:
        if not self.clients:
            return
        payload = json.dumps(self._frame(), separators=(",", ":"))
        await asyncio.gather(*(client.send(payload) for client in tuple(self.clients)), return_exceptions=True)

    def _frame(self) -> dict[str, object]:
        frame = self.environment.viewer_frame(self.selected_agent)
        inspection = frame.get("inspection")
        if isinstance(inspection, dict):
            recurrent_state = getattr(self.policies, "recurrent_state", None)
            if callable(recurrent_state):
                inspection["recurrent_state"] = recurrent_state(
                    str(inspection["type"]), int(inspection["id"])
                )
        frame["stream"] = {
            "mode": "live",
            "policy": self.policy_name,
        }
        return frame

    def _reset_policy(self) -> None:
        reset = getattr(self.policies, "reset", None)
        if callable(reset):
            reset()

    def _mask_policy_state(self) -> None:
        mask_dead = getattr(self.policies, "mask_dead", None)
        if callable(mask_dead):
            mask_dead(self.environment)


class ReplayViewerRuntime:
    """Stream a validated deterministic trajectory through the live viewer protocol."""

    def __init__(self, trajectory: ReplayTrajectory, *, playback_hz: float = 30.0, loop: bool = True):
        if playback_hz <= 0:
            raise ValueError("replay rate must be positive")
        self.trajectory = trajectory
        self.frame_index = 0
        self.frame_interval = 1.0 / playback_hz
        self.loop = loop
        self.paused = False
        self.selected_agent: tuple[str, int] | None = None
        self.clients: set[ServerConnection] = set()
        self._inspection_environment = FishTankEnvironment(trajectory.config)
        self._inspection_environment.reset(seed=trajectory.seed)
        self._inspection_frame = 0

    async def handle(self, websocket: ServerConnection) -> None:
        self.clients.add(websocket)
        await websocket.send(self._payload())
        try:
            async for raw_message in websocket:
                await self.command(json.loads(raw_message))
        finally:
            self.clients.discard(websocket)

    async def command(self, message: dict[str, Any]) -> None:
        command = message.get("command")
        if command == "pause":
            self.paused = True
        elif command == "resume":
            self.paused = False
        elif command == "reset":
            self.frame_index = 0
        elif command == "seek":
            requested = int(message.get("frame", 0))
            self.frame_index = max(0, min(self.trajectory.frame_count - 1, requested))
            # A paused replay has no run-loop broadcasts, so seeking must push
            # the requested frame immediately instead of updating only the UI label.
            await self.broadcast()
        elif command == "select":
            self.selected_agent = _selection_from_message(message)

    async def run(self) -> None:
        while True:
            if not self.paused:
                await self.broadcast()
                if self.frame_index + 1 < self.trajectory.frame_count:
                    self.frame_index += 1
                elif self.loop:
                    self.frame_index = 0
                else:
                    self.paused = True
            await asyncio.sleep(self.frame_interval)

    def _payload(self) -> str:
        frame = self.trajectory.frame(self.frame_index)
        frame["stream"] = {
            "mode": "replay",
            "policy": str(self.trajectory.metadata.get("policy", "recorded")),
            "frame": self.frame_index,
            "frame_count": self.trajectory.frame_count,
            "seed": self.trajectory.seed,
        }
        if self.selected_agent is not None:
            frame["inspection"] = self._inspection(*self.selected_agent)
        return json.dumps(frame, separators=(",", ":"))

    def _inspection(self, entity_type: str, agent_id: int) -> dict[str, object] | None:
        self._seek_inspection_environment(self.frame_index)
        return self._inspection_environment.inspect_agent(entity_type, agent_id)

    def _seek_inspection_environment(self, target_frame: int) -> None:
        if target_frame < self._inspection_frame:
            self._inspection_environment.reset(seed=self.trajectory.seed)
            self._inspection_frame = 0
        while self._inspection_frame < target_frame:
            transition = self._inspection_frame
            self._inspection_environment.step(
                self.trajectory.arrays["prey_actions"][transition],
                self.trajectory.arrays["predator_actions"][transition],
            )
            self._inspection_frame += 1

    async def broadcast(self) -> None:
        if self.clients:
            await asyncio.gather(
                *(client.send(self._payload()) for client in tuple(self.clients)),
                return_exceptions=True,
            )


def _selection_from_message(message: dict[str, Any]) -> tuple[str, int] | None:
    """Parse an optional protocol-1 agent selection command."""
    entity_type = message.get("type")
    agent_id = message.get("id")
    if entity_type is None or agent_id is None:
        return None
    if entity_type not in {"prey", "predator"} or isinstance(agent_id, bool):
        return None
    try:
        return entity_type, int(agent_id)
    except (TypeError, ValueError, OverflowError):
        return None


def _coerce_positive_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a numeric value")
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def _coerce_nonnegative_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer")
    if parsed < 0:
        raise ValueError(f"{name} must be non-negative")
    return parsed


def ecology_config(
    *,
    enabled: bool,
    food_spawn_rate: float | None = None,
    prey_meals_per_offspring: int | None = None,
    predator_captures_per_offspring: int | None = None,
) -> EcologyConfig:
    """Build viewer ecology settings while retaining documented defaults."""
    base = EcologyConfig()
    return replace(
        base,
        enabled=enabled,
        food_spawn_rate_per_second=(
            base.food_spawn_rate_per_second
            if food_spawn_rate is None
            else food_spawn_rate
        ),
        prey_meals_per_offspring=(
            base.prey_meals_per_offspring
            if prey_meals_per_offspring is None
            else prey_meals_per_offspring
        ),
        predator_captures_per_offspring=(
            base.predator_captures_per_offspring
            if predator_captures_per_offspring is None
            else predator_captures_per_offspring
        ),
    )
async def run_server(
    host: str,
    port: int,
    config: EnvironmentConfig,
    send_hz: float,
    *,
    replay: ReplayTrajectory | None = None,
    loop_replay: bool = True,
    policies: Any | None = None,
    policy_name: str = "heuristic",
) -> None:
    runtime = (
        ReplayViewerRuntime(replay, playback_hz=send_hz, loop=loop_replay)
        if replay is not None
        else ViewerRuntime(
            config,
            send_hz=send_hz,
            policies=policies,
            policy_name=policy_name,
        )
    )
    async with serve(runtime.handle, host, port):
        mode = "replay" if replay is not None else "live simulation"
        print(f"Python {mode} viewer: ws://{host}:{port}")
        await runtime.run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream the Python fish-tank simulation to the viewer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--send-hz", type=float, default=20.0)
    parser.add_argument("--world-size", type=float, default=100.0)
    parser.add_argument("--prey", type=int, default=24)
    parser.add_argument("--predators", type=int, default=4)
    parser.add_argument("--food", type=int, default=80)
    parser.add_argument("--replay", type=Path, help="stream a recorded .npz trajectory")
    parser.add_argument("--prey-checkpoint", type=Path, help="run a trained prey checkpoint")
    parser.add_argument(
        "--predator-checkpoint", type=Path, help="run a trained predator checkpoint"
    )
    parser.add_argument("--device", default="cpu", help="PyTorch checkpoint inference device")
    parser.add_argument("--no-loop", action="store_true", help="pause at the final replay frame")
    parser.add_argument(
        "--stage", choices=[stage.value for stage in CurriculumStage], default=CurriculumStage.ECOSYSTEM
    )
    parser.add_argument(
        "--ecology",
        action="store_true",
        help="enable gradual food replenishment and prey/predator reproduction",
    )
    parser.add_argument(
        "--food-spawn-rate",
        type=float,
        help="food particles spawned per simulated second in ecology mode",
    )
    parser.add_argument(
        "--prey-meal-threshold",
        "--prey-meals-per-offspring",
        dest="prey_meals_per_offspring",
        type=int,
        help="food meals a prey must reserve before reproducing",
    )
    parser.add_argument(
        "--predator-capture-threshold",
        "--predator-captures-per-offspring",
        dest="predator_captures_per_offspring",
        type=int,
        help="captures a predator must reserve before reproducing",
    )
    arguments = parser.parse_args()
    ecology_overrides = (
        arguments.food_spawn_rate,
        arguments.prey_meals_per_offspring,
        arguments.predator_captures_per_offspring,
    )
    if not arguments.ecology and any(value is not None for value in ecology_overrides):
        parser.error("ecology rate and threshold options require --ecology")
    base = EnvironmentConfig()
    requested_counts = (arguments.prey, arguments.predators, arguments.food)
    capacities = (
        base.population.max_prey,
        base.population.max_predators,
        base.population.max_food,
    )
    if arguments.world_size <= 0:
        parser.error("--world-size must be positive")
    if any(count < 0 for count in requested_counts):
        parser.error("population counts must be nonnegative")
    if any(count > capacity for count, capacity in zip(requested_counts, capacities, strict=True)):
        parser.error(
            "population exceeds fixed viewer capacity "
            f"(prey={capacities[0]}, predators={capacities[1]}, food={capacities[2]})"
        )
    config = replace(
        base,
        seed=arguments.seed,
        stage=CurriculumStage(arguments.stage),
        world_size=arguments.world_size,
        population=replace(
            base.population,
            prey=arguments.prey,
            predators=arguments.predators,
            food=arguments.food,
        ),
        ecology=ecology_config(
            enabled=arguments.ecology,
            food_spawn_rate=arguments.food_spawn_rate,
            prey_meals_per_offspring=arguments.prey_meals_per_offspring,
            predator_captures_per_offspring=arguments.predator_captures_per_offspring,
        ),
    )
    replay = ReplayTrajectory.load(arguments.replay) if arguments.replay else None
    if arguments.replay is not None and (
        arguments.prey_checkpoint is not None or arguments.predator_checkpoint is not None
    ):
        parser.error("checkpoint options cannot be combined with --replay")
    if arguments.replay is not None and arguments.ecology:
        parser.error("--ecology cannot be combined with --replay; replay uses its recorded config")
    if arguments.predator_checkpoint is not None and arguments.prey_checkpoint is None:
        parser.error("--predator-checkpoint requires --prey-checkpoint")
    policies = None
    policy_name = "heuristic"
    if arguments.prey_checkpoint is not None:
        policies = InspectableCheckpointPolicyPair(
            arguments.prey_checkpoint,
            arguments.predator_checkpoint,
            device=arguments.device,
        )
        policy_name = policies.label
    asyncio.run(
        run_server(
            arguments.host,
            arguments.port,
            config,
            arguments.send_hz,
            replay=replay,
            loop_replay=not arguments.no_loop,
            policies=policies,
            policy_name=policy_name,
        )
    )


if __name__ == "__main__":
    main()
