from dataclasses import replace

import numpy as np
import pytest

from fish_tank.config import (
    CurriculumStage,
    EcologyConfig,
    EnvironmentConfig,
    PopulationConfig,
)
from fish_tank.environment import FishTankEnvironment
from fish_tank.evaluation import (
    PredatorEvaluationPair,
    evaluate,
    heuristic_factory,
    predator_factory,
    random_factory,
    run_episode,
)
from fish_tank.schema import PREDATOR_ACTION_SIZE
from fish_tank.training import ActorCritic, PPOTrainer
from fish_tank.training.collector import CENTRALIZED_FEATURE_SIZE


def short_config(stage: CurriculumStage = CurriculumStage.FORAGING) -> EnvironmentConfig:
    return EnvironmentConfig(
        stage=stage,
        episode_seconds=0.1,
        population=PopulationConfig(
            prey=2, predators=1, food=3, max_prey=3, max_predators=2, max_food=4
        ),
    )


def test_episode_metrics_are_deterministic_and_complete() -> None:
    config = short_config()
    first = run_episode(config, heuristic_factory(config, 8), seed=8, policy_name="heuristic")
    second = run_episode(config, heuristic_factory(config, 8), seed=8, policy_name="heuristic")
    assert first == second
    assert first.steps == config.max_steps
    assert first.truncated
    assert first.policy == "heuristic"
    assert 0 <= first.prey_survival_fraction <= 1
    assert first.prey_births == 0
    assert first.predator_births == 0
    assert first.peak_prey_population >= first.final_prey_population
    assert first.peak_food_population >= first.final_food_population


def test_evaluation_aggregates_multiple_seeds() -> None:
    episodes, summary = evaluate(
        short_config(), random_factory, policy_name="random", seeds=[1, 2, 3]
    )
    assert len(episodes) == 3
    assert summary.episodes == 3
    assert summary.policy == "random"
    assert summary.mean_food_consumed >= 0
    assert summary.mean_prey_births == 0
    assert summary.mean_predator_births == 0
    assert summary.mean_peak_prey_population >= summary.mean_final_prey_population


def test_ecosystem_evaluation_tracks_predator_metrics() -> None:
    config = replace(short_config(), stage=CurriculumStage.ECOSYSTEM)
    episode = run_episode(config, heuristic_factory(config, 3), seed=3, policy_name="heuristic")
    assert 0 <= episode.predator_survival_fraction <= 1
    assert episode.captures >= 0
    assert 0 <= episode.attack_precision <= 1


class _ScriptedClosingPair:
    def act(self, environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
        environment.prey_position[0] = (0, 0, 0)
        environment.predator_position[0] = (5, 0, 0)
        environment.prey_yaw_pitch[0] = (0, 0)
        environment.predator_yaw_pitch[0] = (np.pi, 0)
        environment.prey_velocity[0] = (-1, 0, 0)
        environment.predator_velocity[0] = (-2, 0, 0)
        prey = np.zeros((environment.config.population.max_prey, 3), dtype=np.float32)
        predators = np.zeros(
            (environment.config.population.max_predators, 4), dtype=np.float32
        )
        predators[0, 3] = 1
        return prey, predators


def test_behavior_metrics_track_same_target_progress_attack_spam_and_energy() -> None:
    config = EnvironmentConfig(
        world_size=20,
        physics_hz=60,
        episode_seconds=1 / 60,
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=1, predators=1, food=0, max_prey=1, max_predators=1, max_food=1
        ),
    )

    episode = run_episode(config, _ScriptedClosingPair(), seed=9, policy_name="scripted")

    assert episode.prey_predator_detection_transitions == 1
    assert episode.prey_predator_detection_fraction == 1
    assert episode.predator_prey_tracking_transitions == 1
    assert episode.mean_prey_evasion_progress is not None
    assert episode.mean_prey_evasion_progress < 0
    assert episode.prey_escape_alignment_transitions == 1
    assert episode.mean_prey_escape_alignment == pytest.approx(1.0)
    assert episode.mean_predator_closing_progress is not None
    assert episode.mean_predator_closing_progress > 0
    assert episode.predator_attack_command_fraction == 1
    assert episode.predator_attack_attempts_per_minute == pytest.approx(3600)
    assert episode.prey_energy_spent > 0
    assert episode.predator_energy_spent > config.energy.attack_cost
    assert episode.prey_energy_spent_per_food is None
    assert episode.predator_energy_spent_per_capture is None
    assert [sample.elapsed_seconds for sample in episode.population_curve] == [0, 1 / 60]


class _ImmediateStarvationPair:
    def act(self, environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
        environment.prey_energy[environment.prey_alive] = 1e-8
        environment.predator_energy[environment.predator_alive] = 1e-8
        return (
            np.zeros((environment.config.population.max_prey, 3), dtype=np.float32),
            np.zeros((environment.config.population.max_predators, 4), dtype=np.float32),
        )


def test_collapse_times_and_population_curve_record_terminal_transition() -> None:
    config = EnvironmentConfig(
        physics_hz=20,
        episode_seconds=1,
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=1, predators=1, food=1, max_prey=1, max_predators=1, max_food=1
        ),
    )

    episode = run_episode(config, _ImmediateStarvationPair(), seed=4, policy_name="starve")

    assert episode.prey_collapse_seconds == pytest.approx(config.delta_time)
    assert episode.predator_collapse_seconds == pytest.approx(config.delta_time)
    assert episode.population_curve[0].prey == 1
    assert episode.population_curve[0].predators == 1
    assert episode.population_curve[-1].prey == 0
    assert episode.population_curve[-1].predators == 0


def test_ecology_evaluation_tracks_births_and_population_growth() -> None:
    config = EnvironmentConfig(
        world_size=10,
        episode_seconds=0.1,
        population=PopulationConfig(
            prey=64,
            predators=8,
            food=120,
            max_prey=128,
            max_predators=32,
            max_food=120,
        ),
        ecology=EcologyConfig(
            enabled=True,
            food_spawn_rate_per_second=120,
            prey_meals_per_offspring=1,
            predator_captures_per_offspring=1,
            prey_parent_min_energy=0,
            predator_parent_min_energy=0,
            prey_parent_energy_cost=0,
            predator_parent_energy_cost=0,
        ),
    )

    episode = run_episode(
        config, heuristic_factory(config, 1), seed=1, policy_name="heuristic"
    )

    assert episode.prey_births > 0
    assert episode.predator_births > 0
    assert episode.peak_prey_population > config.population.prey
    assert episode.peak_predator_population > config.population.predators
    assert 0 <= episode.final_food_population <= episode.peak_food_population


def test_predator_checkpoint_evaluation_holds_prey_controller_fixed(tmp_path) -> None:
    config = replace(short_config(), stage=CurriculumStage.ECOSYSTEM)
    instance = FishTankEnvironment(config)
    observation_size = instance.observation_size
    checkpoint = tmp_path / "predator.pt"
    PPOTrainer(
        ActorCritic(
            observation_size,
            PREDATOR_ACTION_SIZE,
            critic_observation_size=observation_size + CENTRALIZED_FEATURE_SIZE,
            hidden_sizes=(8,),
        )
    ).save_checkpoint(checkpoint)
    pair = PredatorEvaluationPair(config, predator="checkpoint", seed=5, checkpoint=checkpoint)
    instance.reset(seed=5)

    prey_actions, predator_actions = pair.act(instance)

    assert prey_actions.shape == (config.population.max_prey, 3)
    assert predator_actions.shape == (
        config.population.max_predators,
        PREDATOR_ACTION_SIZE,
    )
    assert not predator_actions[~instance.predator_alive].any()
    episodes, summary = evaluate(
        config,
        predator_factory("checkpoint", checkpoint=checkpoint),
        policy_name="predator-checkpoint",
        seeds=[4, 5],
    )
    assert len(episodes) == 2
    assert summary.policy == "predator-checkpoint"
