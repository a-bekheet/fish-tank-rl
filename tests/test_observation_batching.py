from dataclasses import replace

import numpy as np

from fish_tank.config import EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import EntityKind


def _scalar_reference(environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
    """Recreate observations through the original one-observer hot path."""
    candidates = (
        np.flatnonzero(environment.food_active),
        np.flatnonzero(environment.prey_alive),
        np.flatnonzero(environment.predator_alive),
    )
    prey = np.zeros_like(environment.prey_observations)
    predators = np.zeros_like(environment.predator_observations)
    for index in candidates[1]:
        environment._encode_observation_into(EntityKind.PREY, int(index), prey[index], candidates)
    for index in candidates[2]:
        environment._encode_observation_into(
            EntityKind.PREDATOR, int(index), predators[index], candidates
        )
    return prey, predators


def test_batched_observations_match_scalar_reference_at_maximum_population() -> None:
    population = PopulationConfig(
        prey=128,
        predators=32,
        food=120,
        max_prey=128,
        max_predators=32,
        max_food=120,
    )
    environment = FishTankEnvironment(replace(EnvironmentConfig(seed=912), population=population))
    rng = np.random.default_rng(55)

    for _ in range(3):
        expected_prey, expected_predators = _scalar_reference(environment)
        np.testing.assert_allclose(environment.prey_observations, expected_prey, rtol=0, atol=1e-7)
        np.testing.assert_allclose(
            environment.predator_observations, expected_predators, rtol=0, atol=1e-7
        )
        environment.step(
            rng.uniform(-1, 1, (population.max_prey, 3)).astype(np.float32),
            rng.uniform(-1, 1, (population.max_predators, 4)).astype(np.float32),
        )


def test_maximum_population_trajectory_remains_seed_deterministic() -> None:
    population = PopulationConfig(
        prey=128,
        predators=32,
        food=120,
        max_prey=128,
        max_predators=32,
        max_food=120,
    )
    config = replace(EnvironmentConfig(seed=73), population=population)
    first = FishTankEnvironment(config)
    second = FishTankEnvironment(config)
    rng = np.random.default_rng(19)

    for _ in range(4):
        prey_actions = rng.uniform(-1, 1, (population.max_prey, 3)).astype(np.float32)
        predator_actions = rng.uniform(-1, 1, (population.max_predators, 4)).astype(np.float32)
        first_result = first.step(prey_actions, predator_actions)
        second_result = second.step(prey_actions, predator_actions)
        np.testing.assert_array_equal(
            first_result.prey_observations, second_result.prey_observations
        )
        np.testing.assert_array_equal(
            first_result.predator_observations, second_result.predator_observations
        )
        np.testing.assert_array_equal(first_result.prey_rewards, second_result.prey_rewards)
        np.testing.assert_array_equal(first_result.predator_rewards, second_result.predator_rewards)
