from pathlib import Path

import numpy as np

from fish_tank.checkpoint_policy import InspectableCheckpointPolicyPair
from fish_tank.config import EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from fish_tank.training.policy import ActorCritic, RecurrentActorCritic
from fish_tank.training.ppo import PPOTrainer, RecurrentPPOTrainer


def config() -> EnvironmentConfig:
    return EnvironmentConfig(
        population=PopulationConfig(
            prey=2,
            predators=1,
            food=1,
            max_prey=3,
            max_predators=2,
            max_food=2,
        )
    )


def save_feed_forward(path: Path, observation_size: int, action_size: int) -> None:
    policy = ActorCritic(
        observation_size,
        action_size,
        critic_observation_size=observation_size + 4,
        hidden_sizes=(8,),
    )
    PPOTrainer(policy).save_checkpoint(path)


def save_recurrent(path: Path, observation_size: int, action_size: int) -> None:
    policy = RecurrentActorCritic(
        observation_size,
        action_size,
        critic_observation_size=observation_size + 4,
        hidden_size=8,
        encoder_size=6,
    )
    RecurrentPPOTrainer(policy).save_checkpoint(path)


def test_recurrent_checkpoint_exposes_and_masks_per_agent_hidden_state(tmp_path) -> None:
    environment = FishTankEnvironment(config())
    prey_path = tmp_path / "prey-gru.pt"
    predator_path = tmp_path / "predator-gru.pt"
    save_recurrent(prey_path, environment.observation_size, PREY_ACTION_SIZE)
    save_recurrent(predator_path, environment.observation_size, PREDATOR_ACTION_SIZE)
    policies = InspectableCheckpointPolicyPair(prey_path, predator_path)

    prey_actions, predator_actions = policies.act(environment)

    assert prey_actions.shape == (3, PREY_ACTION_SIZE)
    assert predator_actions.shape == (2, PREDATOR_ACTION_SIZE)
    state = policies.recurrent_state("prey", 0)
    assert state is not None
    assert state["hidden_size"] == 8
    assert len(state["actor"]) == len(state["critic"]) == 8
    assert state["actor_norm"] > 0

    environment.prey_alive[0] = False
    policies.mask_dead(environment)
    dead_state = policies.recurrent_state("prey", 0)
    assert dead_state is not None
    assert dead_state["actor_norm"] == 0
    assert dead_state["critic_norm"] == 0

    policies.reset()
    assert policies.recurrent_state("prey", 0) is None


def test_feed_forward_checkpoint_reports_no_recurrent_state(tmp_path) -> None:
    environment = FishTankEnvironment(config())
    prey_path = tmp_path / "prey-ff.pt"
    save_feed_forward(prey_path, environment.observation_size, PREY_ACTION_SIZE)
    policies = InspectableCheckpointPolicyPair(prey_path)

    policies.act(environment)

    assert policies.label == "checkpoint ff/none"
    assert policies.recurrent_state("prey", 0) is None
    np.testing.assert_array_equal(
        policies.act(environment)[1],
        np.zeros((2, PREDATOR_ACTION_SIZE), dtype=np.float32),
    )
