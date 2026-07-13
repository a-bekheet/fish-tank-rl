from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fish_tank.config import EcologyConfig, EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import ENTITY_FEATURE_SIZE, SELF_FEATURE_SIZE, EntityKind


def mutation_config(*, enabled: bool = True, standard_deviation: float = 0.08) -> EnvironmentConfig:
    return EnvironmentConfig(
        seed=91,
        population=PopulationConfig(
            prey=1,
            predators=1,
            food=1,
            max_prey=3,
            max_predators=3,
            max_food=2,
        ),
        ecology=EcologyConfig(
            enabled=True,
            prey_meals_per_offspring=1,
            predator_captures_per_offspring=1,
            prey_parent_min_energy=0,
            predator_parent_min_energy=0,
            prey_parent_energy_cost=0,
            predator_parent_energy_cost=0,
            trait_mutation_enabled=enabled,
            trait_mutation_std=standard_deviation,
            trait_multiplier_min=0.8,
            trait_multiplier_max=1.2,
        ),
    )


def test_founders_are_neutral_and_disabled_mutation_inherits_exactly() -> None:
    environment = FishTankEnvironment(mutation_config(enabled=False))
    environment.prey_radius_multiplier[2] = 0.8
    environment._reset_inactive_traits()
    assert environment.prey_radius_multiplier[2] == 1
    environment.prey_max_speed_multiplier[0] = 1.12
    environment.prey_radius_multiplier[0] = 0.87
    environment.prey_vision_range_multiplier[0] = 1.06
    environment.prey_meal_reserve[0] = 1

    environment._reproduce()

    np.testing.assert_array_equal(
        [
            environment.prey_max_speed_multiplier[1],
            environment.prey_radius_multiplier[1],
            environment.prey_vision_range_multiplier[1],
        ],
        np.asarray([1.12, 0.87, 1.06], dtype=np.float32),
    )
    assert np.all(environment.predator_max_speed_multiplier == 1)


def test_mutation_is_seeded_independent_and_clipped() -> None:
    environments = [FishTankEnvironment(mutation_config(standard_deviation=2.0)) for _ in range(2)]
    for environment in environments:
        environment.reset(seed=1234)
        environment.prey_meal_reserve[0] = 1
        environment._reproduce()

    first, second = environments
    traits = np.asarray(
        [
            first.prey_max_speed_multiplier[1],
            first.prey_radius_multiplier[1],
            first.prey_vision_range_multiplier[1],
        ]
    )
    np.testing.assert_array_equal(traits, np.asarray([0.8, 0.8, 1.2], dtype=np.float32))
    np.testing.assert_array_equal(first.prey_max_speed_multiplier, second.prey_max_speed_multiplier)
    np.testing.assert_array_equal(first.prey_radius_multiplier, second.prey_radius_multiplier)
    np.testing.assert_array_equal(
        first.prey_vision_range_multiplier, second.prey_vision_range_multiplier
    )


def test_traits_affect_speed_food_contact_and_capture_reach() -> None:
    environment = FishTankEnvironment(mutation_config(enabled=False))
    environment.prey_max_speed_multiplier[0] = 0.5
    environment.prey_radius_multiplier[0] = 2.0
    environment.prey_position[0] = [0, 0, 0]
    environment.prey_yaw_pitch[0] = [0, 0]
    environment.food_position[0] = [1.5, 0, 0]
    prey_actions = np.zeros((3, 3), dtype=np.float32)
    prey_actions[0, 0] = 1

    for _ in range(600):
        environment._move_fish(
            actions=prey_actions,
            alive=environment.prey_alive,
            position=environment.prey_position,
            velocity=environment.prey_velocity,
            yaw_pitch=environment.prey_yaw_pitch,
            angular_velocity=environment.prey_angular_velocity,
            thrust_state=environment.prey_thrust,
            max_speed=environment.config.movement.prey_max_speed,
            acceleration=environment.config.movement.prey_acceleration,
            turn_rate=environment.config.movement.prey_turn_rate,
            radius=environment.config.fish.prey_radius,
            speed_multiplier=environment.prey_max_speed_multiplier,
            radius_multiplier=environment.prey_radius_multiplier,
        )
    assert np.linalg.norm(environment.prey_velocity[0]) <= 6.0 + 1e-5

    environment.prey_position[0] = [0, 0, 0]
    environment._consume_food()
    assert environment.food_consumed == 1

    environment.prey_alive[0] = True
    environment.prey_radius_multiplier[0] = 1
    environment.prey_position[0] = [3.0, 0, 0]
    environment.predator_position[0] = [0, 0, 0]
    environment.predator_yaw_pitch[0] = [0, 0]
    environment.predator_radius_multiplier[0] = 2
    environment._resolve_attacks(np.asarray([1, 0, 0], dtype=np.float32))
    assert environment.captures == 1


def test_vision_and_observations_expose_physical_variation() -> None:
    environment = FishTankEnvironment(mutation_config(enabled=False))
    environment.prey_position[0] = [0, 0, 0]
    environment.prey_yaw_pitch[0] = [0, 0]
    environment.prey_max_speed_multiplier[0] = 1.1
    environment.prey_radius_multiplier[0] = 0.8
    environment.prey_vision_range_multiplier[0] = 1.5
    environment.food_position[0] = [40, 0, 0]
    environment.predator_position[0] = [20, 0, 0]
    environment.predator_radius_multiplier[0] = 1.2
    environment._encode_all_observations()

    observation = environment.prey_observations[0]
    assert observation[6] == pytest.approx(
        environment.config.movement.prey_max_speed * 1.1
        / environment.config.movement.predator_max_speed
    )
    food_mask = SELF_FEATURE_SIZE + 15
    assert observation[food_mask] == 1
    predator_start = SELF_FEATURE_SIZE + ENTITY_FEATURE_SIZE * (
        environment.config.sensors.food_slots + environment.config.sensors.prey_slots
    )
    assert observation[predator_start + 12] == pytest.approx(
        environment.config.fish.predator_radius
        * 1.2
        / (environment.config.fish.prey_radius * 0.8)
    )
    assert environment._visible_entities(
        EntityKind.PREY,
        0,
        environment.prey_position[0],
        environment.prey_velocity[0],
        *environment._basis(environment.prey_yaw_pitch[0]),
        environment.config.sensors.prey_vision_distance * 1.5,
        EntityKind.FOOD,
    ) == [0]


def test_invalid_trait_mutation_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="trait mutation standard deviation"):
        replace(mutation_config(), ecology=replace(mutation_config().ecology, trait_mutation_std=-1))
    with pytest.raises(ValueError, match="trait multiplier bounds"):
        replace(
            mutation_config(),
            ecology=replace(mutation_config().ecology, trait_multiplier_min=1.01),
        )
