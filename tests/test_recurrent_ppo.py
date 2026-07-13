from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from fish_tank.config import (
    CurriculumStage,
    EcologyConfig,
    EnergyConfig,
    EnvironmentConfig,
    PopulationConfig,
)
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from fish_tank.train import TrainingConfig, run_training
from fish_tank.training import (
    PPOConfig,
    CENTRALIZED_FEATURE_SIZE,
    RecurrentActorCritic,
    RecurrentPPOTrainer,
    RecurrentRolloutBatch,
    RolloutCollector,
    RolloutStorage,
)
from fish_tank.vector_env import SerialVectorEnvironment


def test_recurrent_actions_are_bounded_and_log_prob_reproduces_sequence() -> None:
    torch.manual_seed(3)
    policy = RecurrentActorCritic(
        5, PREY_ACTION_SIZE, critic_observation_size=7, hidden_size=8, encoder_size=6
    )
    observations = torch.randn(4, 2, 5)
    critic_observations = torch.randn(4, 2, 7)
    state = policy.initial_state(2)
    outputs = []
    for step in range(4):
        output = policy.act(observations[step], critic_observations[step], state)
        outputs.append(output)
        state = output.state
    actions = torch.stack([output.actions for output in outputs])
    expected = torch.stack([output.log_prob for output in outputs])

    actual, entropy, values = policy.evaluate_actions_sequence(
        observations,
        actions,
        critic_observations,
        policy.initial_state(2),
        torch.ones(4, 2, dtype=torch.bool),
    )

    assert torch.all(actions > -1.0) and torch.all(actions < 1.0)
    assert torch.allclose(actual, expected, atol=2e-5)
    assert entropy.shape == values.shape == (4, 2)


def test_continuation_mask_resets_only_the_affected_agent() -> None:
    torch.manual_seed(5)
    policy = RecurrentActorCritic(3, 1, hidden_size=4, encoder_size=4)
    observations = torch.randn(2, 2, 3)
    actions = torch.zeros(2, 2, 1)
    continuation = torch.tensor([[False, True], [True, True]])
    sequence_log_prob, _, sequence_values = policy.evaluate_actions_sequence(
        observations,
        actions,
        observations,
        policy.initial_state(2),
        continuation,
    )
    reset_log_prob, _, reset_values = policy.evaluate_actions_sequence(
        observations[1:, :1],
        actions[1:, :1],
        observations[1:, :1],
        policy.initial_state(1),
        torch.ones(1, 1, dtype=torch.bool),
    )

    assert torch.allclose(sequence_log_prob[1, 0], reset_log_prob[0, 0])
    assert torch.allclose(sequence_values[1, 0], reset_values[0, 0])


def _recurrent_rollout(policy: RecurrentActorCritic) -> RolloutStorage:
    torch.manual_seed(11)
    horizon, agents = 4, 3
    storage = RolloutStorage(
        horizon,
        agents,
        policy.observation_size,
        policy.action_size,
        critic_observation_size=policy.critic_observation_size,
        recurrent_hidden_size=policy.hidden_size,
    )
    state = policy.initial_state(agents)
    for step in range(horizon):
        observations = torch.randn(agents, policy.observation_size)
        critic_observations = torch.randn(agents, policy.critic_observation_size)
        with torch.no_grad():
            output = policy.act(observations, critic_observations, state)
            next_critic = torch.randn_like(critic_observations)
            next_values = policy.value(next_critic, output.state)
        storage.add(
            observations=observations,
            critic_observations=critic_observations,
            actions=output.actions,
            log_probs=output.log_prob,
            rewards=torch.randn(agents),
            values=output.value,
            next_values=next_values,
            alive=torch.ones(agents, dtype=torch.bool),
            next_alive=torch.ones(agents, dtype=torch.bool),
            episode_end=step == horizon - 1,
            terminated=step == horizon - 1,
            actor_state=state.actor,
            critic_state=state.critic,
        )
        state = output.state
    storage.compute_returns_and_advantages(0.99, 0.95)
    return storage


def test_recurrent_batch_is_time_major_and_update_is_finite() -> None:
    policy = RecurrentActorCritic(
        6, PREY_ACTION_SIZE, critic_observation_size=9, hidden_size=8, encoder_size=8
    )
    rollout = _recurrent_rollout(policy)
    batch = rollout.recurrent_batch(normalize_advantages=False)
    assert batch.observations.shape[:2] == (4, 3)
    assert batch.initial_actor_state.shape == (3, 8)
    trainer = RecurrentPPOTrainer(
        policy,
        PPOConfig(epochs=2, minibatch_size=5, target_kl=None, learning_rate=1e-3),
    )
    before = [parameter.detach().clone() for parameter in policy.parameters()]

    metrics = trainer.update(rollout)

    assert metrics.updates == 6  # one complete agent sequence per minibatch
    assert all(
        math.isfinite(value)
        for value in (
            metrics.policy_loss,
            metrics.value_loss,
            metrics.entropy,
            metrics.approximate_kl,
            metrics.gradient_norm,
        )
    )
    assert any(
        not torch.equal(old, new) for old, new in zip(before, policy.parameters(), strict=True)
    )


def _select_recurrent_columns(
    batch: RecurrentRolloutBatch, indices: torch.Tensor
) -> RecurrentRolloutBatch:
    return RecurrentRolloutBatch(
        observations=batch.observations[:, indices],
        critic_observations=batch.critic_observations[:, indices],
        actions=batch.actions[:, indices],
        old_log_probs=batch.old_log_probs[:, indices],
        old_values=batch.old_values[:, indices],
        advantages=batch.advantages[:, indices],
        returns=batch.returns[:, indices],
        valid=batch.valid[:, indices],
        continuation=batch.continuation[:, indices],
        initial_actor_state=batch.initial_actor_state[indices],
        initial_critic_state=batch.initial_critic_state[indices],
    )


def test_sparse_recurrent_update_matches_explicitly_compacted_sequences() -> None:
    """Inactive capacity columns must be pure compute overhead, never training input."""
    torch.manual_seed(101)
    policy = RecurrentActorCritic(
        6, PREY_ACTION_SIZE, critic_observation_size=9, hidden_size=8, encoder_size=8
    )
    base = _recurrent_rollout(policy).recurrent_batch(normalize_advantages=False)
    # Model the default 24 live prey in a capacity of 128 by repeating generated
    # columns. Only the first 24 columns contain transitions.
    repetitions = math.ceil(128 / base.valid.shape[1])

    def expanded(tensor: torch.Tensor, *, time_major: bool = True) -> torch.Tensor:
        dimension = 1 if time_major else 0
        repeats = [1] * tensor.ndim
        repeats[dimension] = repetitions
        return tensor.repeat(*repeats).narrow(dimension, 0, 128).clone()

    valid = torch.zeros(base.valid.shape[0], 128, dtype=torch.bool)
    valid[:, :24] = True
    sparse = replace(
        base,
        observations=expanded(base.observations),
        critic_observations=expanded(base.critic_observations),
        actions=expanded(base.actions),
        old_log_probs=expanded(base.old_log_probs),
        old_values=expanded(base.old_values),
        advantages=expanded(base.advantages),
        returns=expanded(base.returns),
        valid=valid,
        continuation=expanded(base.continuation),
        initial_actor_state=expanded(base.initial_actor_state, time_major=False),
        initial_critic_state=expanded(base.initial_critic_state, time_major=False),
    )
    compact = _select_recurrent_columns(sparse, torch.arange(24))
    compact_policy = deepcopy(policy)
    config = PPOConfig(epochs=2, minibatch_size=16, target_kl=None, learning_rate=1e-3)
    sparse_trainer = RecurrentPPOTrainer(policy, config)
    compact_trainer = RecurrentPPOTrainer(compact_policy, config)

    torch.manual_seed(733)
    sparse_metrics = sparse_trainer.update(sparse)
    torch.manual_seed(733)
    compact_metrics = compact_trainer.update(compact)

    assert sparse_metrics == compact_metrics
    assert sparse_metrics.updates == 12
    for sparse_parameter, compact_parameter in zip(
        policy.parameters(), compact_policy.parameters(), strict=True
    ):
        assert torch.equal(sparse_parameter, compact_parameter)


def test_ecology_birth_starts_from_zero_recurrent_state_and_breaks_continuation() -> None:
    config = EnvironmentConfig(
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=1,
            predators=1,
            food=0,
            max_prey=2,
            max_predators=1,
            max_food=1,
        ),
        energy=EnergyConfig(
            initial=1.0,
            maximum=1.0,
            baseline_cost=0.0,
            velocity_squared_cost=0.0,
            acceleration_squared_cost=0.0,
            attack_cost=0.0,
        ),
        ecology=EcologyConfig(
            enabled=True,
            prey_meals_per_offspring=1,
            prey_parent_min_energy=0.6,
            prey_parent_energy_cost=0.25,
        ),
    )
    vector = SerialVectorEnvironment([config])
    observation_size = FishTankEnvironment(config).observation_size
    critic_size = observation_size + CENTRALIZED_FEATURE_SIZE
    prey_policy = RecurrentActorCritic(
        observation_size,
        PREY_ACTION_SIZE,
        critic_observation_size=critic_size,
        hidden_size=8,
        encoder_size=8,
    )
    predator_policy = RecurrentActorCritic(
        observation_size,
        PREDATOR_ACTION_SIZE,
        critic_observation_size=critic_size,
        hidden_size=8,
        encoder_size=8,
    )
    collector = RolloutCollector(
        vector, prey_policy, predator_policy, horizon=2, seed=88
    )
    # Guarantee that slot 1 is born in the first environment step.
    vector.environments[0].prey_meal_reserve[0] = 1

    rollout = collector.collect(gamma=0.99, gae_lambda=0.95).prey
    batch = rollout.recurrent_batch(normalize_advantages=False)

    assert not rollout.alive[0, 1] and rollout.next_alive[0, 1]
    assert rollout.alive[1, 1]
    assert not batch.continuation[0, 1]
    assert torch.count_nonzero(rollout.actor_states[1, 1]) == 0
    assert torch.count_nonzero(rollout.critic_states[1, 1]) == 0
    # The value bootstrap for the newborn observation uses the same reset state.
    with torch.no_grad():
        expected_value = prey_policy.value(
            rollout.critic_observations[1, 1].unsqueeze(0),
            prey_policy.initial_state(1),
        )[0]
    assert torch.allclose(rollout.next_values[0, 1], expected_value)


def test_recurrent_checkpoint_validates_gru_architecture(tmp_path) -> None:
    checkpoint = tmp_path / "recurrent.pt"
    policy = RecurrentActorCritic(4, PREY_ACTION_SIZE, hidden_size=8, encoder_size=6)
    trainer = RecurrentPPOTrainer(policy)
    trainer.update_count = 9
    trainer.save_checkpoint(checkpoint, metadata={"kind": "gru"})

    assert trainer.load_checkpoint(checkpoint) == {"kind": "gru"}
    assert trainer.update_count == 9
    incompatible = RecurrentPPOTrainer(
        RecurrentActorCritic(4, PREY_ACTION_SIZE, hidden_size=7, encoder_size=6)
    )
    with pytest.raises(ValueError, match="architecture"):
        incompatible.load_checkpoint(checkpoint)


def test_public_training_path_runs_recurrent_collector_and_update(tmp_path) -> None:
    environment = EnvironmentConfig(
        stage=CurriculumStage.ECOSYSTEM,
        population=PopulationConfig(
            prey=2,
            predators=1,
            food=3,
            max_prey=3,
            max_predators=2,
            max_food=4,
        ),
        episode_seconds=1 / 60,
    )
    history = run_training(
        TrainingConfig(
            environment=environment,
            updates=1,
            environments=1,
            horizon=2,
            seed=19,
            backend="serial",
            recurrent=True,
            recurrent_hidden_size=8,
            recurrent_encoder_size=8,
            ppo=PPOConfig(epochs=1, minibatch_size=8, target_kl=None),
            checkpoint_directory=tmp_path,
            checkpoint_interval=1,
        )
    )

    assert history[0].completed_episodes == 2
    assert history[0].prey.updates > 0
    assert history[0].predator is not None
    assert history[0].predator.updates > 0
    checkpoint = torch.load(tmp_path / "predator-update-000001.pt", weights_only=False)
    assert checkpoint["policy_config"]["policy_type"] == "recurrent_gru"
    assert checkpoint["policy_config"]["action_size"] == PREDATOR_ACTION_SIZE
