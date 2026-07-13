from __future__ import annotations

from dataclasses import replace

import numpy as np

from fish_tank.baselines import (
    LocalHeuristicPolicyPair,
    LocalHeuristicPredatorPolicy,
    LocalHeuristicPreyPolicy,
    PrivilegedHeuristicPolicyPair,
)
from fish_tank.config import CurriculumStage, EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.evaluation import local_heuristic_factory, privileged_heuristic_factory
from fish_tank.experiments import ExperimentConfig
from fish_tank.imitation import ImitationConfig
from fish_tank.schema import SELF_FEATURE_SIZE
from fish_tank.training.imitation import collect_expert_datasets


def _dense_environment(*, episode_seconds: float = 1.0) -> FishTankEnvironment:
    base = EnvironmentConfig()
    config = replace(
        base,
        world_size=8.0,
        episode_seconds=episode_seconds,
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=8,
            predators=3,
            food=24,
            max_prey=12,
            max_predators=5,
            max_food=30,
        ),
    )
    environment = FishTankEnvironment(config)
    environment.reset(seed=1)
    return environment


def test_local_actions_are_invariant_to_hidden_global_state() -> None:
    environment = _dense_environment()
    prey_policy = LocalHeuristicPreyPolicy()
    predator_policy = LocalHeuristicPredatorPolicy()
    prey_observations = environment.prey_observations.copy()
    predator_observations = environment.predator_observations.copy()
    expected_prey = prey_policy.act(environment)
    expected_predators = predator_policy.act(environment)

    # Move every entity and alter hidden physical state without re-encoding.
    # The local controllers must remain functions of the unchanged observations.
    rng = np.random.default_rng(99)
    for values in (
        environment.food_position,
        environment.food_velocity,
        environment.prey_position,
        environment.prey_velocity,
        environment.predator_position,
        environment.predator_velocity,
    ):
        values[:] = rng.normal(size=values.shape)
    environment.prey_yaw_pitch[:] = rng.normal(size=environment.prey_yaw_pitch.shape)
    environment.predator_yaw_pitch[:] = rng.normal(size=environment.predator_yaw_pitch.shape)
    environment.prey_energy[:] = 0.01
    environment.predator_energy[:] = 0.01

    np.testing.assert_array_equal(environment.prey_observations, prey_observations)
    np.testing.assert_array_equal(environment.predator_observations, predator_observations)
    np.testing.assert_array_equal(prey_policy.act(environment), expected_prey)
    np.testing.assert_array_equal(predator_policy.act(environment), expected_predators)


def test_local_policies_actively_search_when_no_target_is_observed() -> None:
    environment = _dense_environment()
    environment.prey_observations[:, SELF_FEATURE_SIZE:] = 0.0
    environment.predator_observations[:, SELF_FEATURE_SIZE:] = 0.0
    # Keep boundary distances neutral so this isolates the search behavior.
    environment.prey_observations[:, 9:15] = 0.4
    environment.predator_observations[:, 9:15] = 0.4
    prey = LocalHeuristicPreyPolicy().act(environment)
    predators = LocalHeuristicPredatorPolicy().act(environment)

    assert np.all(prey[environment.prey_alive, 0] > 0.0)
    assert np.all(predators[environment.predator_alive, 0] > 0.0)
    assert np.any(np.abs(prey[environment.prey_alive, 1:3]) > 0.1)
    assert np.any(np.abs(predators[environment.predator_alive, 1:3]) > 0.1)
    assert np.all(predators[environment.predator_alive, 3] == -1.0)
    assert np.all(prey[~environment.prey_alive] == 0.0)
    assert np.all(predators[~environment.predator_alive] == 0.0)


def test_local_heuristics_consume_food_and_capture_prey_in_dense_world() -> None:
    environment = _dense_environment(episode_seconds=1.0)
    policies = LocalHeuristicPolicyPair.seeded(1)
    while True:
        result = environment.step(*policies.act(environment))
        if result.terminated or result.truncated:
            break

    # This fixed seed is deliberately a behavioral integration gate: local
    # search must discover targets, pursuit must close range, and observed
    # attack flags must produce successful captures.
    assert environment.food_consumed >= 5
    assert environment.captures >= 1


def test_imitation_defaults_to_local_observation_respecting_expert() -> None:
    environment = _dense_environment()
    expected_prey, expected_predators = LocalHeuristicPolicyPair.seeded(1).act(environment)
    datasets = collect_expert_datasets(
        environment.config,
        steps=1,
        environments=1,
        seed=1,
    )

    np.testing.assert_array_equal(
        datasets["prey"].actions,
        expected_prey[environment.prey_alive],
    )
    np.testing.assert_array_equal(
        datasets["predator"].actions,
        expected_predators[environment.predator_alive],
    )
    assert ImitationConfig().expert == "local"


def test_evaluation_exposes_local_and_privileged_heuristic_names() -> None:
    config = _dense_environment().config
    assert isinstance(local_heuristic_factory(config, 4), LocalHeuristicPolicyPair)
    assert isinstance(privileged_heuristic_factory(config, 4), PrivilegedHeuristicPolicyPair)
    experiment = ExperimentConfig(
        policies=("local-heuristic", "privileged-heuristic"),
        stages=(CurriculumStage.ECOSYSTEM,),
        scenarios=("default",),
        seeds=(1,),
        episode_seconds=1.0,
    )
    assert experiment.policies == ("local-heuristic", "privileged-heuristic")
