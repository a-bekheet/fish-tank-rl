from __future__ import annotations

from dataclasses import replace
import sys

import numpy as np
import torch
import fish_tank.train as train_module

from fish_tank.config import CurriculumStage, EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from fish_tank.train import TrainingConfig, run_training
from fish_tank.training import ActorCritic, PPOConfig
from fish_tank.training.collector import (
    CENTRALIZED_FEATURE_SIZE,
    RolloutCollector,
    aggregate_centralized_features,
)
from fish_tank.vector_env import SerialVectorEnvironment


def tiny_config(*, episode_seconds: float = 1.0) -> EnvironmentConfig:
    return EnvironmentConfig(
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=2,
            predators=1,
            food=3,
            max_prey=3,
            max_predators=2,
            max_food=4,
        ),
        episode_seconds=episode_seconds,
    )


def test_centralized_features_are_shared_aggregates_and_ignore_dead_slots() -> None:
    config = tiny_config()
    vector = SerialVectorEnvironment([config, replace(config, seed=2)])
    result = vector.reset([10, 11])
    result.prey_observations[:, 2] = 999.0  # Capacity slot is dead and must not affect means.

    features = aggregate_centralized_features(result)

    assert features.shape == (2, CENTRALIZED_FEATURE_SIZE)
    np.testing.assert_allclose(features[:, 0], 2 / 3)
    np.testing.assert_allclose(features[:, 1], 1 / 2)
    assert np.max(np.abs(features)) < 999.0


class RecordingSerialEnvironment(SerialVectorEnvironment):
    def __init__(self, configs: list[EnvironmentConfig]):
        super().__init__(configs)
        self.seed_batches: list[list[int | None]] = []

    def reset(self, seeds: list[int | None] | None = None):  # type: ignore[no-untyped-def]
        self.seed_batches.append(list(seeds or []))
        return super().reset(seeds)

    def reset_at(self, indexes, seeds=None):  # type: ignore[no-untyped-def]
        self.seed_batches.append(list(seeds or []))
        return super().reset_at(indexes, seeds)


class MetricSerialEnvironment(SerialVectorEnvironment):
    def __init__(self, configs: list[EnvironmentConfig]):
        super().__init__(configs)
        self.tick = 0

    def step(self, prey_actions, predator_actions):  # type: ignore[no-untyped-def]
        result = super().step(prey_actions, predator_actions)
        self.tick += 1
        result.info[0].update(
            prey_births=self.tick,
            predator_births=2 * self.tick,
            prey_alive=5 + self.tick,
            predators_alive=2 + self.tick,
        )
        return result


def test_collector_selectively_resets_finished_episodes_with_unique_seeds() -> None:
    config = tiny_config(episode_seconds=1 / 60)
    vector = RecordingSerialEnvironment([config, replace(config, seed=2)])
    observation_size = FishTankEnvironment(config).observation_size
    critic_size = observation_size + CENTRALIZED_FEATURE_SIZE
    prey = ActorCritic(
        observation_size, PREY_ACTION_SIZE, critic_observation_size=critic_size, hidden_sizes=(8,)
    )
    predators = ActorCritic(
        observation_size,
        PREDATOR_ACTION_SIZE,
        critic_observation_size=critic_size,
        hidden_sizes=(8,),
    )
    collector = RolloutCollector(vector, prey, predators, horizon=2, seed=100)

    rollouts = collector.collect(gamma=0.99, gae_lambda=0.95)

    assert rollouts.metrics.completed_episodes == 4
    assert rollouts.prey.ready and rollouts.predators.ready
    used_seeds = [seed for batch in vector.seed_batches for seed in batch]
    assert used_seeds == list(range(100, 106))
    assert rollouts.prey.episode_end.all()


def test_collector_reports_births_and_alive_population_from_step_info() -> None:
    config = tiny_config(episode_seconds=1.0)
    vector = MetricSerialEnvironment([config])
    observation_size = FishTankEnvironment(config).observation_size
    critic_size = observation_size + CENTRALIZED_FEATURE_SIZE
    prey = ActorCritic(
        observation_size, PREY_ACTION_SIZE, critic_observation_size=critic_size, hidden_sizes=(8,)
    )
    predators = ActorCritic(
        observation_size,
        PREDATOR_ACTION_SIZE,
        critic_observation_size=critic_size,
        hidden_sizes=(8,),
    )

    metrics = RolloutCollector(vector, prey, predators, horizon=2, seed=100).collect(
        gamma=0.99, gae_lambda=0.95
    ).metrics

    assert metrics.prey_births == 2
    assert metrics.predator_births == 4
    assert metrics.final_prey_alive == 7.0
    assert metrics.final_predator_alive == 4.0
    assert metrics.mean_prey_alive == 6.5
    assert metrics.mean_predator_alive == 3.5


def test_train_cli_builds_optional_ecology_config(monkeypatch) -> None:
    captured: list[TrainingConfig] = []
    monkeypatch.setattr(train_module, "run_training", lambda config: captured.append(config))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fish_tank.train",
            "--ecology",
            "--food-spawn-rate",
            "3.5",
            "--prey-meal-threshold",
            "3",
            "--predator-capture-threshold",
            "4",
            "--observation-noise-std",
            "0.03",
        ],
    )

    train_module.main()

    ecology = captured[0].environment.ecology
    assert ecology.enabled
    assert ecology.food_spawn_rate_per_second == 3.5
    assert ecology.prey_meals_per_offspring == 3
    assert ecology.predator_captures_per_offspring == 4
    assert captured[0].environment.sensors.observation_noise_std == 0.03


def test_train_cli_leaves_ecology_disabled_by_default(monkeypatch) -> None:
    captured: list[TrainingConfig] = []
    monkeypatch.setattr(train_module, "run_training", lambda config: captured.append(config))
    monkeypatch.setattr(sys, "argv", ["fish_tank.train"])

    train_module.main()

    assert captured[0].environment.ecology == EnvironmentConfig().ecology


def test_one_update_training_smoke_saves_both_shared_policies(tmp_path) -> None:
    history = run_training(
        TrainingConfig(
            environment=tiny_config(episode_seconds=0.1),
            updates=1,
            environments=1,
            horizon=2,
            seed=7,
            backend="serial",
            hidden_sizes=(8,),
            ppo=PPOConfig(epochs=1, minibatch_size=8, target_kl=None),
            checkpoint_directory=tmp_path,
            checkpoint_interval=1,
        )
    )

    assert len(history) == 1
    assert history[0].environment_steps == 2
    assert history[0].prey.updates > 0
    assert history[0].predator is not None
    assert history[0].predator.updates > 0
    assert (tmp_path / "prey-update-000001.pt").is_file()
    assert (tmp_path / "predator-update-000001.pt").is_file()
    payload = torch.load(
        tmp_path / "prey-update-000001.pt", map_location="cpu", weights_only=False
    )
    training = payload["metadata"]["training"]
    assert training["environment"]["population"]["prey"] == 2
    assert training["environments"] == 1
    assert training["horizon"] == 2
    assert training["ppo"]["epochs"] == 1
    assert training["train_prey"] is True


def test_species_can_use_different_feed_forward_architectures(tmp_path) -> None:
    run_training(
        TrainingConfig(
            environment=tiny_config(episode_seconds=0.1),
            updates=1,
            environments=1,
            horizon=2,
            seed=8,
            backend="serial",
            prey_hidden_sizes=(8,),
            predator_hidden_sizes=(12, 6),
            ppo=PPOConfig(epochs=1, minibatch_size=8, target_kl=None),
            checkpoint_directory=tmp_path,
            checkpoint_interval=1,
        )
    )

    prey = torch.load(
        tmp_path / "prey-update-000001.pt", map_location="cpu", weights_only=False
    )
    predator = torch.load(
        tmp_path / "predator-update-000001.pt", map_location="cpu", weights_only=False
    )
    assert prey["policy_config"]["hidden_sizes"] == (8,)
    assert predator["policy_config"]["hidden_sizes"] == (12, 6)
