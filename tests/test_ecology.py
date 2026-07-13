from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fish_tank.config import (
    CurriculumStage,
    EcologyConfig,
    EnergyConfig,
    EnvironmentConfig,
    FoodConfig,
    PopulationConfig,
)
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE


def ecology_config(
    *,
    prey: int = 1,
    predators: int = 1,
    food: int = 1,
    max_prey: int = 3,
    max_predators: int = 3,
    max_food: int = 3,
    physics_hz: int = 10,
    spawn_rate: float = 2.0,
    lifetime: float = 80.0,
) -> EnvironmentConfig:
    return EnvironmentConfig(
        seed=42,
        stage=CurriculumStage.ECOSYSTEM,
        physics_hz=physics_hz,
        episode_seconds=20,
        population=PopulationConfig(
            prey=prey,
            predators=predators,
            food=food,
            max_prey=max_prey,
            max_predators=max_predators,
            max_food=max_food,
        ),
        food=FoodConfig(drift_strength=0, drift_damping=0, lifetime_seconds=lifetime),
        energy=EnergyConfig(
            initial=1,
            maximum=1,
            baseline_cost=0,
            velocity_squared_cost=0,
            acceleration_squared_cost=0,
            attack_cost=0,
        ),
        ecology=EcologyConfig(
            enabled=True,
            food_spawn_rate_per_second=spawn_rate,
            prey_meals_per_offspring=1,
            predator_captures_per_offspring=1,
            prey_parent_min_energy=0.6,
            predator_parent_min_energy=0.6,
            prey_parent_energy_cost=0.25,
            predator_parent_energy_cost=0.3,
            prey_offspring_energy_fraction=0.4,
            predator_offspring_energy_fraction=0.45,
            offspring_spawn_jitter=0.5,
        ),
    )


def actions(environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
    pop = environment.config.population
    return (
        np.zeros((pop.max_prey, PREY_ACTION_SIZE), dtype=np.float32),
        np.zeros((pop.max_predators, PREDATOR_ACTION_SIZE), dtype=np.float32),
    )


def test_food_spawns_at_rate_until_saturated_without_banked_credit() -> None:
    environment = FishTankEnvironment(ecology_config(predators=0, food=1))
    prey_actions, predator_actions = actions(environment)

    for _ in range(4):
        environment.step(prey_actions, predator_actions)
        assert np.count_nonzero(environment.food_active) == 1
    environment.step(prey_actions, predator_actions)
    assert np.count_nonzero(environment.food_active) == 2
    for _ in range(5):
        environment.step(prey_actions, predator_actions)
    assert np.count_nonzero(environment.food_active) == 3

    # Saturation cannot bank credit that would refill a later vacancy immediately.
    for _ in range(20):
        environment.step(prey_actions, predator_actions)
    environment._deactivate_food(0)
    environment.step(prey_actions, predator_actions)
    assert not environment.food_active[0]
    for _ in range(4):
        environment.step(prey_actions, predator_actions)
    assert environment.food_active[0]


def test_consumed_and_expired_food_stay_vacant_until_spawn_interval() -> None:
    environment = FishTankEnvironment(
        ecology_config(predators=0, food=2, max_food=2, spawn_rate=1, lifetime=0.2)
    )
    prey_actions, predator_actions = actions(environment)
    environment.food_position[0] = environment.prey_position[0]
    environment.food_position[1] = environment.prey_position[0] + 20
    environment.food_age[1] = 0.2

    environment.step(prey_actions, predator_actions)
    assert environment.food_consumed == 1
    assert not np.any(environment.food_active)
    assert environment.food_spawn_accumulator == 0.1

    for _ in range(8):
        environment.step(prey_actions, predator_actions)
    assert not np.any(environment.food_active)
    environment.step(prey_actions, predator_actions)
    assert np.count_nonzero(environment.food_active) == 1


def test_food_meal_reproduces_prey_with_stable_slot_and_exact_energy() -> None:
    environment = FishTankEnvironment(ecology_config(predators=0, food=1, max_food=1))
    prey_actions, predator_actions = actions(environment)
    environment.prey_energy[0] = 0.7
    environment.food_position[0] = environment.prey_position[0]

    result = environment.step(prey_actions, predator_actions)

    assert result.info["prey_births"] == 1
    np.testing.assert_array_equal(np.flatnonzero(environment.prey_alive), [0, 1])
    # The meal adds 0.22, then reproduction charges its exact 0.25 cost.
    assert np.isclose(environment.prey_energy[0], 0.67)
    assert np.isclose(environment.prey_energy[1], 0.4)
    assert environment.prey_meal_reserve[0] == 0
    assert np.all(environment.prey_velocity[1] == 0)
    assert np.all(environment.prey_angular_velocity[1] == 0)
    assert np.all(environment.prey_last_actions[1] == 0)


def test_successful_capture_reproduces_predator_and_initializes_cooldown() -> None:
    environment = FishTankEnvironment(ecology_config(food=0, max_food=1))
    prey_actions, predator_actions = actions(environment)
    environment.predator_position[0] = [0, 0, 0]
    environment.predator_yaw_pitch[0] = [0, 0]
    environment.predator_energy[0] = 0.7
    environment.prey_position[0] = [1, 0, 0]
    predator_actions[0, 3] = 1

    result = environment.step(prey_actions, predator_actions)

    assert environment.captures == 1
    assert result.info["predator_births"] == 1
    np.testing.assert_array_equal(np.flatnonzero(environment.predator_alive), [0, 1])
    assert np.isclose(environment.predator_energy[0], 0.7)
    assert np.isclose(environment.predator_energy[1], 0.45)
    assert environment.predator_capture_reserve[0] == 0
    assert environment.predator_attack_cooldown[1] == 0


def test_capacity_blocks_birth_without_spending_reserve_or_energy() -> None:
    config = ecology_config(prey=2, max_prey=2, predators=0, food=0, max_food=1)
    environment = FishTankEnvironment(config)
    environment.prey_meal_reserve[0] = 1
    environment.prey_energy[0] = 0.8

    environment._reproduce()

    assert environment.prey_births == 0
    assert environment.prey_meal_reserve[0] == 1
    assert environment.prey_energy[0] == np.float32(0.8)


def test_slot_killed_this_step_reports_death_and_is_not_reused_for_birth() -> None:
    config = ecology_config(prey=2, max_prey=2, predators=1, food=0, max_food=1)
    environment = FishTankEnvironment(config)
    prey_actions, predator_actions = actions(environment)
    environment.predator_position[0] = [0, 0, 0]
    environment.predator_yaw_pitch[0] = [0, 0]
    environment.prey_position[0] = [1, 0, 0]
    environment.prey_position[1] = [20, 20, 20]
    environment.prey_meal_reserve[1] = 1
    predator_actions[0, 3] = 1

    result = environment.step(prey_actions, predator_actions)

    assert result.prey_died[0]
    assert not result.prey_alive[0]
    assert environment.prey_births == 0
    assert environment.prey_meal_reserve[1] == 1

    environment.step(prey_actions, np.zeros_like(predator_actions))
    assert environment.prey_alive[0]
    assert environment.prey_births == 1


def test_ecology_reset_and_births_are_seed_deterministic() -> None:
    config = ecology_config(predators=0, food=0, max_food=2)
    first = FishTankEnvironment(config)
    second = FishTankEnvironment(config)
    for environment in (first, second):
        environment.reset(seed=123)
        environment.prey_meal_reserve[0] = 1
        environment._reproduce()

    np.testing.assert_array_equal(first.prey_position, second.prey_position)
    np.testing.assert_array_equal(first.prey_yaw_pitch, second.prey_yaw_pitch)
    np.testing.assert_array_equal(first.prey_energy, second.prey_energy)
    assert first._info() == second._info()

    first.reset(seed=123)
    assert first.prey_births == first.predator_births == 0
    assert first.food_spawn_accumulator == 0
    assert not np.any(first.prey_meal_reserve)
    assert not np.any(first.predator_capture_reserve)


def test_disabled_ecology_preserves_immediate_replacement_and_no_births() -> None:
    config = ecology_config(predators=0, food=1, max_food=1)
    config = replace(config, ecology=replace(config.ecology, enabled=False))
    environment = FishTankEnvironment(config)
    prey_actions, predator_actions = actions(environment)
    old_position = environment.food_position[0].copy()
    environment.food_position[0] = environment.prey_position[0]

    environment.step(prey_actions, predator_actions)

    assert environment.food_active[0]
    assert environment.food_age[0] == 0
    assert not np.array_equal(environment.food_position[0], old_position)
    assert environment.prey_meal_reserve[0] == 0
    assert environment.prey_births == environment.predator_births == 0


def test_parent_minimum_energy_must_cover_reproduction_cost() -> None:
    with pytest.raises(ValueError, match="minimum energy must cover"):
        replace(
            ecology_config(),
            ecology=replace(
                ecology_config().ecology,
                prey_parent_min_energy=0.2,
                prey_parent_energy_cost=0.3,
            ),
        )
