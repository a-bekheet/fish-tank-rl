from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fish_tank.config import (
    CurriculumStage,
    EnergyConfig,
    EnvironmentConfig,
    FoodConfig,
    PopulationConfig,
    SensorConfig,
)
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import (
    ENTITY_FEATURE_SIZE,
    PREDATOR_ACTION_SIZE,
    PREY_ACTION_SIZE,
    SELF_FEATURE_SIZE,
)


def actions_for(environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
    population = environment.config.population
    return (
        np.zeros((population.max_prey, PREY_ACTION_SIZE), dtype=np.float32),
        np.zeros((population.max_predators, PREDATOR_ACTION_SIZE), dtype=np.float32),
    )


def small_config(
    *,
    stage: CurriculumStage = CurriculumStage.ECOSYSTEM,
    prey: int = 1,
    predators: int = 1,
    food: int = 1,
    episode_seconds: float = 10.0,
) -> EnvironmentConfig:
    return EnvironmentConfig(
        seed=17,
        stage=stage,
        episode_seconds=episode_seconds,
        population=PopulationConfig(
            prey=prey,
            predators=predators,
            food=food,
            max_prey=max(2, prey),
            max_predators=max(2, predators),
            max_food=max(2, food),
        ),
        food=FoodConfig(drift_strength=0.0, drift_damping=0.0, lifetime_seconds=80.0),
    )


def assert_results_equal(left: object, right: object) -> None:
    for name in (
        "prey_observations",
        "predator_observations",
        "prey_rewards",
        "predator_rewards",
        "prey_alive",
        "predator_alive",
    ):
        np.testing.assert_array_equal(getattr(left, name), getattr(right, name))
    assert left.terminated == right.terminated
    assert left.truncated == right.truncated
    assert left.info == right.info


def test_default_population_counts_and_capacity() -> None:
    environment = FishTankEnvironment()
    population = environment.config.population

    assert (population.prey, population.predators, population.food) == (24, 4, 80)
    assert population.max_food == 120
    assert np.count_nonzero(environment.prey_alive) == 24
    assert np.count_nonzero(environment.predator_alive) == 4
    assert np.count_nonzero(environment.food_active) == 80


def test_reset_and_steps_are_deterministic_for_a_seed() -> None:
    first = FishTankEnvironment(small_config(prey=2, predators=2, food=2))
    second = FishTankEnvironment(small_config(prey=2, predators=2, food=2))

    assert_results_equal(first.reset(seed=1234), second.reset(seed=1234))
    rng = np.random.default_rng(99)
    for _ in range(8):
        prey_actions = rng.uniform(-1, 1, (2, PREY_ACTION_SIZE)).astype(np.float32)
        predator_actions = rng.uniform(-1, 1, (2, PREDATOR_ACTION_SIZE)).astype(np.float32)
        assert_results_equal(
            first.step(prey_actions, predator_actions),
            second.step(prey_actions, predator_actions),
        )

    # A seed override is reproducible and actually overrides the configured seed.
    configured_position = first.reset().prey_observations.copy()
    overridden_position = first.reset(seed=4321).prey_observations.copy()
    assert not np.array_equal(configured_position, overridden_position)


def test_observation_reward_and_alive_mask_shapes_are_fixed_capacity() -> None:
    environment = FishTankEnvironment()
    result = environment.reset()
    population = environment.config.population
    sensors = environment.config.sensors
    observation_size = SELF_FEATURE_SIZE + ENTITY_FEATURE_SIZE * (
        sensors.food_slots + sensors.prey_slots + sensors.predator_slots
    )

    assert result.prey_observations.shape == (population.max_prey, observation_size)
    assert result.predator_observations.shape == (population.max_predators, observation_size)
    assert result.prey_rewards.shape == (population.max_prey,)
    assert result.predator_rewards.shape == (population.max_predators,)
    assert result.prey_alive.shape == (population.max_prey,)
    assert result.predator_alive.shape == (population.max_predators,)
    assert result.prey_alive.dtype == np.bool_
    assert result.predator_alive.dtype == np.bool_
    assert np.all(result.prey_observations[~result.prey_alive] == 0)
    assert np.all(result.predator_observations[~result.predator_alive] == 0)

    entity_features = result.prey_observations[:, SELF_FEATURE_SIZE:].reshape(
        population.max_prey, -1, ENTITY_FEATURE_SIZE
    )
    visibility_masks = entity_features[:, :, 15]
    assert np.all((visibility_masks == 0) | (visibility_masks == 1))
    assert np.all(entity_features[visibility_masks == 0] == 0)


def test_foraging_curriculum_disables_predators() -> None:
    config = small_config(stage=CurriculumStage.FORAGING, prey=2, predators=2, food=2)
    environment = FishTankEnvironment(config)
    result = environment.reset()

    assert not config.predator_enabled
    assert not np.any(result.predator_alive)
    assert np.all(result.predator_observations == 0)
    assert result.info["stage"] == CurriculumStage.FORAGING.value
    assert result.info["predators_alive"] == 0

    prey_actions, predator_actions = actions_for(environment)
    predator_actions[:] = 1
    after_step = environment.step(prey_actions, predator_actions)
    assert not np.any(after_step.predator_alive)
    assert environment.captures == 0
    assert environment.failed_attacks == 0


@pytest.mark.parametrize(
    ("prey_shape", "predator_shape", "message"),
    [
        ((1, PREY_ACTION_SIZE), (2, PREDATOR_ACTION_SIZE), "prey actions"),
        ((2, PREY_ACTION_SIZE), (1, PREDATOR_ACTION_SIZE), "predator actions"),
        ((2, PREY_ACTION_SIZE + 1), (2, PREDATOR_ACTION_SIZE), "prey actions"),
    ],
)
def test_action_shapes_are_validated(
    prey_shape: tuple[int, int], predator_shape: tuple[int, int], message: str
) -> None:
    environment = FishTankEnvironment(small_config())
    with pytest.raises(ValueError, match=message):
        environment.step(
            np.zeros(prey_shape, dtype=np.float32),
            np.zeros(predator_shape, dtype=np.float32),
        )


def test_actions_are_clipped_to_normalized_bounds() -> None:
    config = small_config(stage=CurriculumStage.FORAGING, predators=0, food=0)
    clipped = FishTankEnvironment(config)
    bounded = FishTankEnvironment(config)
    extreme_actions = np.array([[8.0, -9.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    bounded_actions = np.array([[1.0, -1.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)

    clipped_result = clipped.step(extreme_actions)
    bounded_result = bounded.step(bounded_actions)

    np.testing.assert_array_equal(clipped.prey_position, bounded.prey_position)
    np.testing.assert_array_equal(clipped.prey_velocity, bounded.prey_velocity)
    np.testing.assert_array_equal(clipped.prey_yaw_pitch, bounded.prey_yaw_pitch)
    assert_results_equal(clipped_result, bounded_result)


def test_food_is_consumed_on_contact_and_immediately_respawned() -> None:
    environment = FishTankEnvironment(
        small_config(stage=CurriculumStage.FORAGING, predators=0, food=1)
    )
    prey_actions, _ = actions_for(environment)
    environment.prey_position[0] = 0
    environment.prey_velocity[0] = 0
    environment.food_position[0] = 0
    environment.food_velocity[0] = 0
    environment.prey_energy[0] = 0.4

    result = environment.step(prey_actions)

    assert environment.food_consumed == 1
    assert result.info["food_consumed"] == 1
    assert result.prey_rewards[0] >= environment.config.rewards.food
    assert environment.prey_energy[0] > 0.4
    assert environment.food_active[0]
    assert environment.food_age[0] == 0
    assert not np.array_equal(environment.food_position[0], np.zeros(3, dtype=np.float32))


def position_attack_target(environment: FishTankEnvironment, target: np.ndarray) -> None:
    environment.predator_position[0] = 0
    environment.predator_velocity[0] = 0
    environment.predator_yaw_pitch[0] = 0  # forward is +x
    environment.prey_position[0] = target
    environment.prey_velocity[0] = 0
    environment._encode_all_observations()


def test_attack_requires_range_cone_activation_and_zero_cooldown() -> None:
    environment = FishTankEnvironment(small_config(food=0))
    prey_actions, predator_actions = actions_for(environment)
    predator_actions[0, 3] = 1.0

    # In range but behind the predator: attack fails and starts the cooldown.
    position_attack_target(environment, np.array([-1.0, 0.0, 0.0], dtype=np.float32))
    first = environment.step(prey_actions, predator_actions)
    assert first.prey_alive[0]
    assert first.predator_rewards[0] < 0
    assert environment.failed_attacks == 1
    assert environment.predator_attack_cooldown[0] > 0

    # A valid target cannot be captured while that cooldown remains active.
    position_attack_target(environment, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    environment.step(prey_actions, predator_actions)
    assert environment.prey_alive[0]
    assert environment.captures == 0

    # Below-threshold output does not attack even after the cooldown is cleared.
    environment.predator_attack_cooldown[0] = 0
    predator_actions[0, 3] = environment.config.fish.attack_threshold
    environment.step(prey_actions, predator_actions)
    assert environment.prey_alive[0]

    # An active attack against a target in both range and cone captures it.
    predator_actions[0, 3] = 1
    result = environment.step(prey_actions, predator_actions)
    assert not result.prey_alive[0]
    assert environment.captures == 1
    assert result.predator_rewards[0] >= (
        environment.config.rewards.predator_capture
        - environment.config.rewards.predator_approach_potential
    )


def test_attack_fails_for_target_beyond_capture_radius() -> None:
    environment = FishTankEnvironment(small_config(food=0))
    prey_actions, predator_actions = actions_for(environment)
    predator_actions[0, 3] = 1
    position_attack_target(
        environment,
        np.array([environment.config.fish.attack_radius + 0.5, 0.0, 0.0], dtype=np.float32),
    )

    result = environment.step(prey_actions, predator_actions)

    assert result.prey_alive[0]
    assert environment.captures == 0
    assert environment.failed_attacks == 1


def test_starved_fish_die_and_do_not_respawn_during_episode() -> None:
    energy = EnergyConfig(initial=0.001, baseline_cost=1.0)
    config = replace(
        small_config(stage=CurriculumStage.FORAGING, predators=0, food=0),
        energy=energy,
    )
    environment = FishTankEnvironment(config)
    prey_actions, _ = actions_for(environment)

    result = environment.step(prey_actions)
    assert result.terminated
    assert not result.prey_alive[0]
    assert result.prey_rewards[0] == pytest.approx(
        config.rewards.prey_death
        + config.rewards.prey_survival_per_second * config.delta_time
    )

    environment.step(prey_actions)
    assert not environment.prey_alive[0]
    assert environment.prey_energy[0] == 0


def test_episode_terminates_when_all_predators_starve() -> None:
    energy = EnergyConfig(initial=0.001, baseline_cost=1.0)
    environment = FishTankEnvironment(replace(small_config(food=0), energy=energy))
    prey_actions, predator_actions = actions_for(environment)

    result = environment.step(prey_actions, predator_actions)

    assert result.terminated
    assert not np.any(result.predator_alive)
    assert not np.any(result.prey_alive)


def test_episode_truncates_at_configured_maximum_step() -> None:
    config = small_config(
        stage=CurriculumStage.FORAGING,
        predators=0,
        food=0,
        episode_seconds=1 / 60,
    )
    environment = FishTankEnvironment(config)
    prey_actions, _ = actions_for(environment)

    result = environment.step(prey_actions)

    assert result.truncated
    assert result.info["step"] == config.max_steps == 1
    assert not result.terminated


def test_viewer_frame_is_an_isolated_snapshot() -> None:
    environment = FishTankEnvironment(small_config(food=1))
    frame = environment.viewer_frame()
    original_prey_position = environment.prey_position.copy()
    original_food_position = environment.food_position.copy()
    original_energy = environment.prey_energy.copy()

    frame["prey"]["position"][0][0] = 9999
    frame["prey"]["velocity"][0][0] = 9999
    frame["prey"]["energy"][0] = 9999
    frame["food"]["position"][0][0] = 9999
    frame["metrics"]["captures"] = 9999

    np.testing.assert_array_equal(environment.prey_position, original_prey_position)
    np.testing.assert_array_equal(environment.food_position, original_food_position)
    np.testing.assert_array_equal(environment.prey_energy, original_energy)
    assert environment.captures == 0
    assert environment.viewer_frame()["prey"]["position"][0][0] != 9999


def test_viewer_agent_ids_and_inspection_are_stable() -> None:
    environment = FishTankEnvironment(small_config(prey=2, predators=1, food=0))
    prey_actions, predator_actions = actions_for(environment)
    prey_actions[1] = [0.5, -0.25, 0.75]

    result = environment.step(prey_actions, predator_actions)
    frame = environment.viewer_frame(("prey", 1))

    assert frame["prey"]["id"] == [0, 1]
    assert frame["predators"]["id"] == [0]
    inspection = frame["inspection"]
    assert inspection["type"] == "prey"
    assert inspection["id"] == inspection["dense_index"] == 1
    assert inspection["alive"]
    assert inspection["last_action"] == [0.5, -0.25, 0.75]
    assert inspection["reward"] == result.prey_rewards[1]
    assert len(inspection["observation"]) == environment.observation_size
    assert inspection["recurrent_state"] is None

    environment.prey_alive[0] = False
    assert environment.viewer_frame()["prey"]["id"] == [1]


def test_yaw_action_persists_when_no_wall_collision_occurs() -> None:
    environment = FishTankEnvironment(
        small_config(stage=CurriculumStage.FORAGING, predators=0, food=0)
    )
    prey_actions, _ = actions_for(environment)
    environment.prey_position[0] = 0
    environment.prey_velocity[0] = 0
    environment.prey_yaw_pitch[0] = 0
    prey_actions[0, 1] = 1

    environment.step(prey_actions)

    assert environment.prey_yaw_pitch[0, 0] == pytest.approx(
        environment.config.movement.prey_turn_rate * environment.config.delta_time
    )


def test_local_up_agrees_with_positive_pitch_direction() -> None:
    environment = FishTankEnvironment(small_config())
    forward, right, up = environment._basis(np.zeros(2, dtype=np.float32))

    np.testing.assert_allclose(forward, [1, 0, 0])
    np.testing.assert_allclose(right, [0, 0, 1])
    np.testing.assert_allclose(up, [0, 1, 0])
    assert environment._to_local(np.array([0, 1, 0], dtype=np.float32), forward, right, up)[1] > 0


def test_unseeded_resets_vary_but_explicit_seed_replays() -> None:
    environment = FishTankEnvironment(small_config(prey=2, food=2))
    environment.reset()
    first = environment.prey_position.copy()
    environment.reset()
    second = environment.prey_position.copy()
    assert not np.array_equal(first, second)

    environment.reset(seed=987)
    replay_one = environment.prey_position.copy()
    environment.reset(seed=987)
    replay_two = environment.prey_position.copy()
    np.testing.assert_array_equal(replay_one, replay_two)


def test_non_finite_actions_are_rejected() -> None:
    environment = FishTankEnvironment(small_config())
    prey_actions, predator_actions = actions_for(environment)
    prey_actions[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        environment.step(prey_actions, predator_actions)


def test_death_terminal_mask_preserves_individual_death_transition() -> None:
    energy = EnergyConfig(initial=0.001, baseline_cost=1.0)
    environment = FishTankEnvironment(
        replace(small_config(stage=CurriculumStage.FORAGING, predators=0, food=0), energy=energy)
    )
    prey_actions, _ = actions_for(environment)

    result = environment.step(prey_actions)

    assert result.prey_died[0]
    assert not result.prey_alive[0]
    assert result.prey_rewards[0] < 0


def test_observation_noise_preserves_padding_types_flags_and_masks() -> None:
    config = replace(
        small_config(stage=CurriculumStage.FORAGING, predators=0, food=1),
        sensors=SensorConfig(observation_noise_std=0.2),
    )
    environment = FishTankEnvironment(config)
    environment.prey_position[0] = 0
    environment.prey_yaw_pitch[0] = 0
    environment.food_position[0] = [5, 0, 0]
    environment._encode_all_observations()
    slots = environment.prey_observations[0, SELF_FEATURE_SIZE:].reshape(-1, ENTITY_FEATURE_SIZE)

    assert np.all((slots[:, 15] == 0) | (slots[:, 15] == 1))
    assert np.all((slots[:, 9:12] == 0) | (slots[:, 9:12] == 1))
    assert np.all((slots[:, 13:15] == 0) | (slots[:, 13:15] == 1))
    assert np.all(slots[slots[:, 15] == 0] == 0)


def test_negative_observation_noise_is_rejected() -> None:
    with pytest.raises(ValueError, match="observation noise"):
        EnvironmentConfig(sensors=SensorConfig(observation_noise_std=-0.01))


def test_food_approach_potential_rewards_progress_not_retreat() -> None:
    config = replace(
        small_config(stage=CurriculumStage.FORAGING, predators=0, food=1),
        food=FoodConfig(drift_strength=0, drift_damping=0, lifetime_seconds=80),
    )
    toward = FishTankEnvironment(config)
    away = FishTankEnvironment(config)
    for environment, velocity in ((toward, 5.0), (away, -5.0)):
        environment.prey_position[0] = 0
        environment.prey_velocity[0] = [velocity, 0, 0]
        environment.prey_yaw_pitch[0] = 0
        environment.food_position[0] = [10, 0, 0]
        environment.food_velocity[0] = 0
        environment._encode_all_observations()

    toward_actions, _ = actions_for(toward)
    away_actions, _ = actions_for(away)
    toward_result = toward.step(toward_actions)
    away_result = away.step(away_actions)

    assert toward_result.prey_rewards[0] > away_result.prey_rewards[0]


def test_predator_pursuit_and_prey_evasion_potentials_reward_progress() -> None:
    config = small_config(prey=1, predators=1, food=0)
    pursuing = FishTankEnvironment(config)
    retreating = FishTankEnvironment(config)
    for environment, predator_speed in ((pursuing, 5.0), (retreating, -5.0)):
        environment.predator_position[0] = 0
        environment.predator_velocity[0] = [predator_speed, 0, 0]
        environment.predator_yaw_pitch[0] = 0
        environment.prey_position[0] = [10, 0, 0]
        environment.prey_velocity[0] = 0
        environment.prey_yaw_pitch[0] = [np.pi, 0]
        environment._encode_all_observations()
    prey_actions, predator_actions = actions_for(pursuing)
    pursue_result = pursuing.step(prey_actions, predator_actions)
    retreat_result = retreating.step(prey_actions, predator_actions)
    assert pursue_result.predator_rewards[0] > retreat_result.predator_rewards[0]

    escaping = FishTankEnvironment(config)
    approaching = FishTankEnvironment(config)
    for environment, prey_speed in ((escaping, 5.0), (approaching, -5.0)):
        environment.predator_position[0] = 0
        environment.predator_velocity[0] = 0
        environment.predator_yaw_pitch[0] = 0
        environment.prey_position[0] = [10, 0, 0]
        environment.prey_velocity[0] = [prey_speed, 0, 0]
        environment.prey_yaw_pitch[0] = [np.pi, 0]
        environment._encode_all_observations()
    escape_result = escaping.step(prey_actions, predator_actions)
    approach_result = approaching.step(prey_actions, predator_actions)
    assert escape_result.prey_rewards[0] > approach_result.prey_rewards[0]
