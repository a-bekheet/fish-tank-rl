from dataclasses import replace

import numpy as np

from fish_tank.config import EnvironmentConfig, PopulationConfig
from fish_tank.vector_env import ProcessVectorEnvironment, SerialVectorEnvironment


def configs() -> list[EnvironmentConfig]:
    population = PopulationConfig(
        prey=2, predators=1, food=3, max_prey=3, max_predators=2, max_food=4
    )
    base = EnvironmentConfig(population=population, episode_seconds=2)
    return [replace(base, seed=11), replace(base, seed=12)]


def actions(vector: SerialVectorEnvironment | ProcessVectorEnvironment) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((vector.num_environments, 3, 3), dtype=np.float32),
        np.zeros((vector.num_environments, 2, 4), dtype=np.float32),
    )


def assert_batch_contract(result: object) -> None:
    assert result.prey_observations.shape[:2] == (2, 3)
    assert result.predator_observations.shape[:2] == (2, 2)
    assert result.prey_rewards.shape == (2, 3)
    assert result.predator_rewards.shape == (2, 2)
    assert result.prey_died.shape == (2, 3)
    assert result.terminated.shape == (2,)
    assert len(result.info) == 2


def test_serial_vector_environment_stacks_fixed_shapes_and_unique_seeds() -> None:
    vector = SerialVectorEnvironment(configs())
    reset = vector.reset([101, 202])
    assert_batch_contract(reset)
    assert not np.array_equal(reset.prey_observations[0], reset.prey_observations[1])
    stepped = vector.step(*actions(vector))
    assert_batch_contract(stepped)
    assert [info["step"] for info in stepped.info] == [1, 1]


def test_process_vector_environment_matches_serial_for_same_seeds_and_actions() -> None:
    serial = SerialVectorEnvironment(configs())
    with ProcessVectorEnvironment(configs()) as parallel:
        serial_reset = serial.reset([55, 66])
        parallel_reset = parallel.reset([55, 66])
        np.testing.assert_array_equal(serial_reset.prey_observations, parallel_reset.prey_observations)
        prey_actions, predator_actions = actions(serial)
        serial_step = serial.step(prey_actions, predator_actions)
        parallel_step = parallel.step(prey_actions, predator_actions)
        np.testing.assert_array_equal(serial_step.prey_observations, parallel_step.prey_observations)
        np.testing.assert_array_equal(serial_step.predator_observations, parallel_step.predator_observations)
        np.testing.assert_array_equal(serial_step.prey_rewards, parallel_step.prey_rewards)


def test_selective_reset_does_not_reset_other_environments() -> None:
    vector = SerialVectorEnvironment(configs())
    vector.step(*actions(vector))
    reset = vector.reset_at([1], [99])
    assert reset[1].info["step"] == 0
    assert vector.environments[0].step_count == 1
