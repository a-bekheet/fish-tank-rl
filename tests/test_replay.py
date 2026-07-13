from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fish_tank.config import EcologyConfig, EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.replay import ReplayFormatError, ReplayMismatchError, ReplayTrajectory, TrajectoryRecorder


def small_config() -> EnvironmentConfig:
    return EnvironmentConfig(
        seed=73,
        episode_seconds=0.05,
        population=PopulationConfig(
            prey=3, predators=1, food=4, max_prey=4, max_predators=2, max_food=6
        ),
    )


def record(path: Path) -> tuple[ReplayTrajectory, list[dict[str, object]]]:
    environment = FishTankEnvironment(small_config())
    recorder = TrajectoryRecorder(environment, seed=991)
    expected_frames = [environment.viewer_frame()]
    rng = np.random.default_rng(19)
    while True:
        result = recorder.step(
            rng.uniform(-1, 1, (4, 3)).astype(np.float32),
            rng.uniform(-1, 1, (2, 4)).astype(np.float32),
        )
        expected_frames.append(environment.viewer_frame())
        if result.terminated or result.truncated:
            break
    saved = recorder.save(path)
    return ReplayTrajectory.load(saved), expected_frames


def test_round_trip_streams_exact_protocol_one_frames(tmp_path: Path) -> None:
    trajectory, expected_frames = record(tmp_path / "episode.npz")

    assert trajectory.seed == 991
    assert trajectory.step_count == 3
    assert trajectory.frame_count == 4
    assert trajectory.config == small_config()
    assert list(trajectory.iter_frames()) == expected_frames
    assert trajectory.frame(-1) == expected_frames[-1]
    assert all(frame["protocol"] == 1 for frame in trajectory.iter_frames())


def test_loaded_actions_reproduce_every_outcome(tmp_path: Path) -> None:
    trajectory, _ = record(tmp_path / "episode")

    assert trajectory.verify_reproduction()
    assert trajectory.arrays["prey_alive"].shape == (4, 4)
    assert trajectory.arrays["prey_died"].shape == (3, 4)
    assert trajectory.arrays["terminated"].dtype == np.bool_
    assert trajectory.arrays["truncated"][-1]


def test_archive_contains_no_object_arrays(tmp_path: Path) -> None:
    trajectory, _ = record(tmp_path / "safe.npz")

    assert all(array.dtype.kind != "O" for array in trajectory.arrays.values())
    with np.load(tmp_path / "safe.npz", allow_pickle=False) as archive:
        assert archive["metadata_json"].dtype == np.uint8
        assert int(archive["format_version"]) == 1


def test_tampered_outcome_is_detected(tmp_path: Path) -> None:
    trajectory, _ = record(tmp_path / "episode.npz")
    trajectory.arrays["prey_rewards"][0, 0] += 1

    with pytest.raises(ReplayMismatchError, match="prey rewards"):
        trajectory.verify_reproduction()


def test_unsupported_version_is_rejected(tmp_path: Path) -> None:
    trajectory, _ = record(tmp_path / "episode.npz")
    trajectory.arrays["format_version"] = np.asarray(99, dtype=np.int16)
    invalid = tmp_path / "future.npz"
    np.savez_compressed(invalid, **trajectory.arrays)

    with pytest.raises(ReplayFormatError, match="unsupported replay format"):
        ReplayTrajectory.load(invalid)


def test_recorder_refuses_steps_after_terminal() -> None:
    config = replace(small_config(), episode_seconds=1 / 60)
    recorder = TrajectoryRecorder(FishTankEnvironment(config))
    recorder.step(np.zeros((4, 3), dtype=np.float32))

    with pytest.raises(RuntimeError, match="episode has finished"):
        recorder.step(np.zeros((4, 3), dtype=np.float32))


def test_ecology_config_metrics_and_hidden_state_round_trip(tmp_path: Path) -> None:
    config = replace(
        small_config(),
        ecology=EcologyConfig(enabled=True, food_spawn_rate_per_second=120.0),
    )
    environment = FishTankEnvironment(config)
    recorder = TrajectoryRecorder(environment, seed=17)
    recorder.step(
        np.zeros((config.population.max_prey, 3), dtype=np.float32),
        np.zeros((config.population.max_predators, 4), dtype=np.float32),
    )

    trajectory = ReplayTrajectory.load(recorder.save(tmp_path / "ecology.npz"))

    assert trajectory.config.ecology == config.ecology
    assert trajectory.frame(1)["metrics"]["food_active"] == int(
        np.count_nonzero(environment.food_active)
    )
    assert trajectory.frame(1)["metrics"]["prey_births"] == environment.prey_births
    assert trajectory.frame(1)["metrics"]["predator_births"] == environment.predator_births
    assert trajectory.arrays["food_active"].dtype == np.bool_
    assert trajectory.arrays["prey_meal_reserve"].dtype == np.int32
    assert trajectory.arrays["frame_prey_max_speed_multiplier"].dtype == np.float32
    assert trajectory.frame(1)["prey"]["radius_multiplier"] == [1.0, 1.0, 1.0]
    assert trajectory.verify_reproduction()

    trajectory.arrays["prey_meal_reserve"][0, 0] += 1
    with pytest.raises(ReplayMismatchError, match="prey meal reserve"):
        trajectory.verify_reproduction()
