from __future__ import annotations

from dataclasses import replace

from .config import CurriculumStage, EnvironmentConfig, FoodDistribution, PopulationConfig


def foraging(*, seed: int = 1) -> EnvironmentConfig:
    return replace(EnvironmentConfig(), seed=seed, stage=CurriculumStage.FORAGING)


def ecosystem(*, seed: int = 1) -> EnvironmentConfig:
    return replace(EnvironmentConfig(), seed=seed, stage=CurriculumStage.ECOSYSTEM)


def population_shift(
    *,
    prey: int,
    predators: int,
    food: int,
    seed: int = 1,
) -> EnvironmentConfig:
    base = EnvironmentConfig()
    population = PopulationConfig(
        prey=prey,
        predators=predators,
        food=food,
        max_prey=max(base.population.max_prey, prey),
        max_predators=max(base.population.max_predators, predators),
        max_food=max(base.population.max_food, food),
    )
    return replace(base, seed=seed, population=population)


def noisy_observations(*, standard_deviation: float = 0.03, seed: int = 1) -> EnvironmentConfig:
    if standard_deviation < 0:
        raise ValueError("observation noise standard deviation cannot be negative")
    base = EnvironmentConfig()
    sensors = replace(base.sensors, observation_noise_std=standard_deviation)
    return replace(base, seed=seed, sensors=sensors)


def food_distribution(
    distribution: FoodDistribution, *, seed: int = 1
) -> EnvironmentConfig:
    base = EnvironmentConfig()
    return replace(
        base,
        seed=seed,
        food=replace(base.food, spatial_distribution=distribution),
    )


def generalization_suite(*, seed: int = 1) -> dict[str, EnvironmentConfig]:
    """Named unseen-density/noise scenarios required by the version-one report."""
    return {
        "default": ecosystem(seed=seed),
        "sparse_resources": population_shift(prey=24, predators=4, food=40, seed=seed),
        "dense_resources": population_shift(prey=24, predators=4, food=120, seed=seed),
        "low_population": population_shift(prey=12, predators=2, food=80, seed=seed),
        "high_population": population_shift(prey=48, predators=8, food=100, seed=seed),
        "observation_noise": noisy_observations(seed=seed),
        "clustered_food": food_distribution(FoodDistribution.CLUSTERED, seed=seed),
        "depth_biased_food": food_distribution(FoodDistribution.DEPTH_BIASED, seed=seed),
    }
