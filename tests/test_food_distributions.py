from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fish_tank.config import (
    EnvironmentConfig,
    FoodConfig,
    FoodDistribution,
    PopulationConfig,
)
from fish_tank.environment import FishTankEnvironment


def distribution_config(distribution: FoodDistribution) -> EnvironmentConfig:
    return EnvironmentConfig(
        seed=37,
        population=PopulationConfig(
            prey=0,
            predators=0,
            food=120,
            max_prey=1,
            max_predators=1,
            max_food=120,
        ),
        food=FoodConfig(spatial_distribution=distribution),
    )


@pytest.mark.parametrize("distribution", list(FoodDistribution))
def test_food_distributions_are_seeded_reproducible_and_bounded(
    distribution: FoodDistribution,
) -> None:
    first = FishTankEnvironment(distribution_config(distribution))
    second = FishTankEnvironment(distribution_config(distribution))

    np.testing.assert_array_equal(first.food_position, second.food_position)
    np.testing.assert_array_equal(first.food_velocity, second.food_velocity)
    first.reset(seed=991)
    second.reset(seed=991)
    np.testing.assert_array_equal(first.food_position, second.food_position)
    limit = first.config.world_size / 2 - first.config.food.radius
    assert np.all(first.food_position[first.food_active] >= -limit)
    assert np.all(first.food_position[first.food_active] <= limit)


def test_clustered_and_depth_biased_initial_positions_have_distinct_structure() -> None:
    clustered = FishTankEnvironment(distribution_config(FoodDistribution.CLUSTERED))
    depth_biased = FishTankEnvironment(distribution_config(FoodDistribution.DEPTH_BIASED))
    uniform = FishTankEnvironment(distribution_config(FoodDistribution.UNIFORM))

    relative = (
        clustered.food_position[:, None, :] - clustered.food_cluster_centers[None, :, :]
    )
    nearest_center = np.linalg.norm(relative, axis=2).min(axis=1)
    assert np.median(nearest_center) < clustered.config.world_size * 0.12
    assert depth_biased.food_position[:, 1].mean() < -12
    assert depth_biased.food_position[:, 1].mean() < uniform.food_position[:, 1].mean() - 10


@pytest.mark.parametrize(
    "distribution", (FoodDistribution.CLUSTERED, FoodDistribution.DEPTH_BIASED)
)
def test_respawns_continue_using_configured_spatial_distribution(
    distribution: FoodDistribution,
) -> None:
    environment = FishTankEnvironment(distribution_config(distribution))
    samples = []
    for _ in range(240):
        environment._respawn_food(0)
        samples.append(environment.food_position[0].copy())
    positions = np.asarray(samples)

    if distribution == FoodDistribution.CLUSTERED:
        relative = positions[:, None, :] - environment.food_cluster_centers[None, :, :]
        assert np.median(np.linalg.norm(relative, axis=2).min(axis=1)) < 12
    else:
        assert positions[:, 1].mean() < -12


@pytest.mark.parametrize(
    "food",
    (
        FoodConfig(cluster_count=0),
        FoodConfig(cluster_spread_fraction=0),
        FoodConfig(depth_bias_exponent=0),
        replace(FoodConfig(), spatial_distribution="unknown"),  # type: ignore[arg-type]
    ),
)
def test_invalid_food_distribution_configuration_is_rejected(food: FoodConfig) -> None:
    with pytest.raises(ValueError, match="food|distribution"):
        EnvironmentConfig(food=food)
