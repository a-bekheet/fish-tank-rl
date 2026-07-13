import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np

from fish_tank.config import EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.replay import ReplayTrajectory, TrajectoryRecorder
from fish_tank.viewer_server import ReplayViewerRuntime, ViewerRuntime, ecology_config


class InspectablePolicies:
    def __init__(self) -> None:
        self.reset_count = 0
        self.mask_count = 0

    def act(self, environment):
        pop = environment.config.population
        return (
            np.zeros((pop.max_prey, 3), dtype=np.float32),
            np.zeros((pop.max_predators, 4), dtype=np.float32),
        )

    def reset(self) -> None:
        self.reset_count += 1

    def mask_dead(self, environment) -> None:
        del environment
        self.mask_count += 1

    def recurrent_state(self, entity_type, agent_id):
        return {"type": entity_type, "slot": agent_id, "actor": [0.25]}


def test_viewer_ecology_config_retains_defaults_and_accepts_rates() -> None:
    defaults = ecology_config(enabled=True)
    configured = ecology_config(
        enabled=True,
        food_spawn_rate=7.5,
        prey_meals_per_offspring=3,
        predator_captures_per_offspring=4,
    )

    assert defaults.enabled
    assert defaults.food_spawn_rate_per_second == 2.0
    assert configured.food_spawn_rate_per_second == 7.5
    assert configured.prey_meals_per_offspring == 3
    assert configured.predator_captures_per_offspring == 4


def trajectory(tmp_path: Path) -> ReplayTrajectory:
    config = EnvironmentConfig(
        episode_seconds=1 / 60,
        population=PopulationConfig(
            prey=1, predators=0, food=1, max_prey=2, max_predators=1, max_food=2
        ),
    )
    recorder = TrajectoryRecorder(FishTankEnvironment(config), seed=5)
    recorder.step(np.zeros((2, 3), dtype=np.float32))
    return ReplayTrajectory.load(recorder.save(tmp_path / "viewer.npz"))


def test_replay_runtime_pause_reset_and_seek(tmp_path) -> None:
    runtime = ReplayViewerRuntime(trajectory(tmp_path), playback_hz=30)
    runtime.broadcast = AsyncMock()
    assert runtime.frame_index == 0

    asyncio.run(runtime.command({"command": "seek", "frame": 999}))
    assert runtime.frame_index == runtime.trajectory.frame_count - 1
    runtime.broadcast.assert_awaited_once()
    asyncio.run(runtime.command({"command": "reset"}))
    assert runtime.frame_index == 0
    asyncio.run(runtime.command({"command": "pause"}))
    assert runtime.paused
    asyncio.run(runtime.command({"command": "resume"}))
    assert not runtime.paused


def test_live_runtime_selects_stable_agent_slot() -> None:
    runtime = ViewerRuntime(
        EnvironmentConfig(
            population=PopulationConfig(
                prey=1, predators=1, food=0, max_prey=2, max_predators=2, max_food=1
            )
        )
    )

    asyncio.run(runtime.command({"command": "select", "type": "predator", "id": 0}))
    frame = runtime._frame()

    assert runtime.selected_agent == ("predator", 0)
    assert frame["inspection"]["type"] == "predator"
    assert frame["inspection"]["observation"] is not None
    assert frame["stream"] == {"mode": "live", "policy": "heuristic"}
    asyncio.run(runtime.command({"command": "select"}))
    assert runtime.selected_agent is None


def test_live_runtime_exposes_policy_state_and_resets_checkpoint_adapter() -> None:
    policies = InspectablePolicies()
    runtime = ViewerRuntime(
        EnvironmentConfig(
            population=PopulationConfig(
                prey=1, predators=0, food=0, max_prey=1, max_predators=1, max_food=1
            )
        ),
        policies=policies,
        policy_name="checkpoint gru/none",
    )
    asyncio.run(runtime.command({"command": "select", "type": "prey", "id": 0}))

    frame = runtime._frame()

    assert frame["stream"]["policy"] == "checkpoint gru/none"
    assert frame["inspection"]["recurrent_state"] == {
        "type": "prey",
        "slot": 0,
        "actor": [0.25],
    }
    runtime._mask_policy_state()
    assert policies.mask_count == 1
    asyncio.run(runtime.command({"command": "reset", "seed": 7}))
    assert policies.reset_count == 1


def test_replay_runtime_adds_optional_inspection_without_changing_archive(tmp_path) -> None:
    runtime = ReplayViewerRuntime(trajectory(tmp_path), playback_hz=30)
    asyncio.run(runtime.command({"command": "select", "type": "prey", "id": 0}))

    frame = json.loads(runtime._payload())

    assert frame["protocol"] == 1
    assert frame["prey"]["id"] == [0]
    assert frame["inspection"]["id"] == 0
    expected_observation_size = FishTankEnvironment(runtime.trajectory.config).observation_size
    assert len(frame["inspection"]["observation"]) == expected_observation_size
    assert frame["inspection"]["last_action"] == [0.0, 0.0, 0.0]
    assert frame["inspection"]["attack_cooldown"] == 0.0
    assert frame["stream"] == {
        "mode": "replay",
        "policy": "recorded",
        "frame": 0,
        "frame_count": 2,
        "seed": 5,
    }

    asyncio.run(runtime.command({"command": "seek", "frame": 1}))
    final_inspection = json.loads(runtime._payload())["inspection"]
    asyncio.run(runtime.command({"command": "seek", "frame": 0}))
    rewound_inspection = json.loads(runtime._payload())["inspection"]
    assert final_inspection["last_action"] == [0.0, 0.0, 0.0]
    assert rewound_inspection == frame["inspection"]
