import pytest

from fish_tank.config import CurriculumStage, FoodDistribution
from fish_tank.scenarios import foraging, generalization_suite, noisy_observations


def test_foraging_scenario_disables_predators_without_changing_configured_count() -> None:
    config = foraging(seed=9)
    assert config.stage == CurriculumStage.FORAGING
    assert not config.predator_enabled
    assert config.population.predators == 4
    assert config.seed == 9


def test_generalization_suite_covers_density_resource_and_noise_shifts() -> None:
    suite = generalization_suite(seed=42)
    assert set(suite) == {
        "default",
        "sparse_resources",
        "dense_resources",
        "low_population",
        "high_population",
        "observation_noise",
        "clustered_food",
        "depth_biased_food",
    }
    assert all(config.seed == 42 for config in suite.values())
    assert suite["sparse_resources"].population.food < suite["default"].population.food
    assert suite["high_population"].population.prey > suite["default"].population.prey
    assert suite["observation_noise"].sensors.observation_noise_std > 0
    assert suite["clustered_food"].food.spatial_distribution == FoodDistribution.CLUSTERED
    assert (
        suite["depth_biased_food"].food.spatial_distribution
        == FoodDistribution.DEPTH_BIASED
    )


def test_negative_observation_noise_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        noisy_observations(standard_deviation=-0.1)
