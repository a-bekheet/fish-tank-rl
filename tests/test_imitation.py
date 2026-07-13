from __future__ import annotations

import numpy as np
import torch

from fish_tank.baselines import HeuristicPredatorPolicy
from fish_tank.config import CurriculumStage, EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.imitation import ImitationConfig, run_imitation
from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from fish_tank.training import PPOTrainer
from fish_tank.training.imitation import (
    clone_actor,
    collect_expert_datasets,
    make_policy,
)


def _environment() -> EnvironmentConfig:
    return EnvironmentConfig(
        world_size=40.0,
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=4,
            predators=2,
            food=8,
            max_prey=7,
            max_predators=5,
            max_food=12,
        ),
        episode_seconds=10.0,
    )


def test_expert_collection_contains_only_alive_agents_and_local_observations() -> None:
    config = _environment()
    datasets = collect_expert_datasets(config, steps=3, environments=2, seed=4)
    observation_size = FishTankEnvironment(config).observation_size

    assert datasets["prey"].observations.shape == (3 * 2 * 4, observation_size)
    assert datasets["prey"].actions.shape == (3 * 2 * 4, PREY_ACTION_SIZE)
    assert datasets["predator"].observations.shape == (3 * 2 * 2, observation_size)
    assert datasets["predator"].actions.shape == (3 * 2 * 2, PREDATOR_ACTION_SIZE)
    assert np.isfinite(datasets["prey"].observations).all()


def test_heuristic_predator_uses_negative_inactive_and_positive_active_attack() -> None:
    config = EnvironmentConfig(
        world_size=20.0,
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=1,
            predators=1,
            food=1,
            max_prey=2,
            max_predators=2,
            max_food=2,
        ),
    )
    environment = FishTankEnvironment(config)
    environment.reset(seed=3)
    environment.predator_position[0] = 0.0
    environment.predator_yaw_pitch[0] = 0.0
    environment.predator_attack_cooldown[0] = 0.0
    environment.prey_position[0] = np.array([5.0, 0.0, 0.0], dtype=np.float32)
    policy = HeuristicPredatorPolicy()

    inactive = policy.act(environment)
    environment.prey_position[0] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    active = policy.act(environment)

    assert inactive[0, 3] == -1.0
    assert active[0, 3] == 1.0
    assert inactive[1, 3] == active[1, 3] == 0.0  # Dead capacity slot.


def test_clone_actor_reduces_validation_error_without_changing_critic() -> None:
    config = EnvironmentConfig(
        world_size=12.0,
        episode_seconds=2.0,
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=8,
            predators=3,
            food=12,
            max_prey=12,
            max_predators=5,
            max_food=20,
        ),
    )
    # Preserve the historical sparse privileged-expert fixture; imitation now
    # defaults to the observation-respecting local expert.
    sparse_dataset = collect_expert_datasets(
        config, steps=512, environments=2, seed=31, expert="privileged"
    )["predator"]
    positive = sparse_dataset.actions[:, 3] > 0.5
    dataset = type(sparse_dataset)(
        np.concatenate(
            (
                sparse_dataset.observations,
                np.repeat(sparse_dataset.observations[positive], 20, axis=0),
            )
        ),
        np.concatenate(
            (
                sparse_dataset.actions,
                np.repeat(sparse_dataset.actions[positive], 20, axis=0),
            )
        ),
    )
    observation_size = dataset.observations.shape[1]
    torch.manual_seed(31)
    policy = make_policy(
        observation_size,
        PREDATOR_ACTION_SIZE,
        hidden_sizes=(32, 32),
        device="cpu",
    )
    critic_before = {
        name: value.detach().clone() for name, value in policy.critic.state_dict().items()
    }

    metrics = clone_actor(
        policy,
        dataset,
        species="predator",
        epochs=30,
        batch_size=128,
        learning_rate=3e-3,
        positive_attack_weight=100.0,
        seed=31,
    )

    assert metrics.final_training_mse < metrics.initial_training_mse
    assert metrics.final_validation_mse < metrics.initial_validation_mse
    assert metrics.expert_positive_attacks == 210
    assert metrics.validation_positive_attacks == 42
    assert metrics.final_positive_attack_output is not None
    assert metrics.final_positive_attack_output > 0.5
    assert metrics.final_positive_attack_recall == 1.0
    assert all(
        torch.equal(value, policy.critic.state_dict()[name])
        for name, value in critic_before.items()
    )


def test_predator_warm_start_checkpoint_loads_in_ppo(tmp_path) -> None:
    checkpoint = tmp_path / "predator-imitation.pt"
    config = ImitationConfig(
        environment=_environment(),
        sample_steps=32,
        environments=2,
        epochs=20,
        batch_size=32,
        learning_rate=3e-3,
        species="predator",
        hidden_sizes=(32, 32),
        seed=21,
        predator_checkpoint=checkpoint,
    )

    metrics = run_imitation(config)[0]

    assert metrics.final_validation_mse < metrics.initial_validation_mse
    observation_size = FishTankEnvironment(config.environment).observation_size
    resumed = make_policy(
        observation_size,
        PREDATOR_ACTION_SIZE,
        hidden_sizes=config.hidden_sizes,
        device="cpu",
    )
    metadata = PPOTrainer(resumed).load_checkpoint(checkpoint)
    assert metadata["initialization"] == "behavioral_cloning"
    assert metadata["species"] == "predator"
    assert metadata["predator_attack_log_std"] == -2.0
    torch.testing.assert_close(resumed.log_std[:3], torch.full((3,), -0.5), rtol=0, atol=0)
    torch.testing.assert_close(resumed.log_std[3], torch.tensor(-2.0), rtol=0, atol=0)
    assert resumed.log_std[3].exp() < resumed.log_std[0].exp() / 4
