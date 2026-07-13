from __future__ import annotations

import math

import pytest
import torch

from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from fish_tank.training import ActorCritic, PPOConfig, PPOTrainer, RolloutStorage


def test_tanh_policy_actions_are_bounded_and_log_prob_is_reproducible() -> None:
    torch.manual_seed(7)
    policy = ActorCritic(12, PREY_ACTION_SIZE, hidden_sizes=(32, 32))
    observations = torch.randn(16, 12)

    output = policy.act(observations)
    evaluated_log_prob, entropy, values = policy.evaluate_actions(
        observations, output.actions
    )

    assert output.actions.shape == (16, PREY_ACTION_SIZE)
    assert torch.all(output.actions > -1.0)
    assert torch.all(output.actions < 1.0)
    assert torch.allclose(output.log_prob, evaluated_log_prob, atol=2e-5)
    assert entropy.shape == values.shape == (16,)
    assert torch.isfinite(output.log_prob).all()


def test_centralized_critic_has_independent_input_and_predator_action_size() -> None:
    policy = ActorCritic(
        10,
        PREDATOR_ACTION_SIZE,
        critic_observation_size=27,
        hidden_sizes=(16,),
    )
    output = policy.act(torch.randn(5, 10), torch.randn(5, 27), deterministic=True)

    assert output.actions.shape == (5, PREDATOR_ACTION_SIZE)
    assert output.value.shape == (5,)


def _storage(horizon: int = 3, agents: int = 2) -> RolloutStorage:
    return RolloutStorage(horizon, agents, 2, 1, critic_observation_size=3)


def _add_transition(
    storage: RolloutStorage,
    *,
    rewards: list[float],
    values: list[float],
    next_values: list[float],
    alive: list[bool],
    next_alive: list[bool],
    episode_end: bool = False,
    terminated: bool = False,
) -> None:
    agents = len(rewards)
    storage.add(
        observations=torch.zeros(agents, 2),
        critic_observations=torch.zeros(agents, 3),
        actions=torch.zeros(agents, 1),
        log_probs=torch.zeros(agents),
        rewards=torch.tensor(rewards),
        values=torch.tensor(values),
        next_values=torch.tensor(next_values),
        alive=torch.tensor(alive),
        next_alive=torch.tensor(next_alive),
        episode_end=episode_end,
        terminated=terminated,
    )


def test_gae_stops_at_agent_death_and_excludes_dead_samples() -> None:
    storage = _storage()
    _add_transition(
        storage,
        rewards=[1, 1],
        values=[0, 0],
        next_values=[10, 0],
        alive=[True, True],
        next_alive=[False, True],
    )
    _add_transition(
        storage,
        rewards=[100, 1],
        values=[0, 0],
        next_values=[100, 0],
        alive=[False, True],
        next_alive=[False, True],
    )
    _add_transition(
        storage,
        rewards=[100, 1],
        values=[0, 0],
        next_values=[100, 0],
        alive=[False, True],
        next_alive=[False, True],
        episode_end=True,
        terminated=True,
    )
    storage.compute_returns_and_advantages(gamma=1.0, gae_lambda=1.0)

    assert storage.advantages[:, 0].tolist() == [1.0, 0.0, 0.0]
    assert storage.advantages[:, 1].tolist() == [3.0, 2.0, 1.0]
    batch = storage.batch(normalize_advantages=False)
    assert batch.observations.shape[0] == 4
    assert batch.advantages.tolist() == [1.0, 3.0, 2.0, 1.0]


def test_time_limit_bootstraps_but_does_not_leak_across_reset() -> None:
    storage = RolloutStorage(2, 1, 1, 1)
    for reward, next_value, episode_end in ((1.0, 5.0, True), (100.0, 0.0, False)):
        storage.add(
            observations=torch.zeros(1, 1),
            critic_observations=torch.zeros(1, 1),
            actions=torch.zeros(1, 1),
            log_probs=torch.zeros(1),
            rewards=torch.tensor([reward]),
            values=torch.zeros(1),
            next_values=torch.tensor([next_value]),
            alive=torch.ones(1, dtype=torch.bool),
            next_alive=torch.ones(1, dtype=torch.bool),
            episode_end=episode_end,
            terminated=False,
        )
    storage.compute_returns_and_advantages(gamma=0.9, gae_lambda=1.0)

    assert storage.advantages[0, 0].item() == pytest.approx(5.5)
    assert storage.advantages[1, 0].item() == pytest.approx(100.0)


def _random_rollout(policy: ActorCritic) -> RolloutStorage:
    torch.manual_seed(11)
    horizon, agents = 4, 3
    storage = RolloutStorage(
        horizon,
        agents,
        policy.observation_size,
        policy.action_size,
        critic_observation_size=policy.critic_observation_size,
    )
    for step in range(horizon):
        observations = torch.randn(agents, policy.observation_size)
        critic_observations = torch.randn(agents, policy.critic_observation_size)
        with torch.no_grad():
            output = policy.act(observations, critic_observations)
            next_values = policy.value(torch.randn_like(critic_observations))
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
        )
    storage.compute_returns_and_advantages(0.99, 0.95)
    return storage


def test_ppo_update_is_finite_clipped_and_changes_parameters() -> None:
    policy = ActorCritic(6, PREY_ACTION_SIZE, critic_observation_size=9, hidden_sizes=(16, 16))
    rollout = _random_rollout(policy)
    trainer = PPOTrainer(
        policy,
        PPOConfig(epochs=2, minibatch_size=5, target_kl=None, learning_rate=1e-3),
    )
    before = [parameter.detach().clone() for parameter in policy.parameters()]

    metrics = trainer.update(rollout)

    assert metrics.updates == 6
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
    assert 0.0 <= metrics.clip_fraction <= 1.0
    assert any(not torch.equal(old, new) for old, new in zip(before, policy.parameters(), strict=True))


def test_checkpoint_round_trip_restores_policy_optimizer_and_metadata(tmp_path) -> None:
    policy = ActorCritic(4, PREY_ACTION_SIZE, hidden_sizes=(8,))
    trainer = PPOTrainer(policy, PPOConfig(epochs=1, minibatch_size=2))
    trainer.update_count = 17
    checkpoint = tmp_path / "prey.pt"
    expected = {name: value.detach().clone() for name, value in policy.state_dict().items()}
    trainer.save_checkpoint(checkpoint, metadata={"stage": "foraging", "seed": 42})
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(10)

    metadata = trainer.load_checkpoint(checkpoint)

    assert metadata == {"stage": "foraging", "seed": 42}
    assert trainer.update_count == 17
    assert all(torch.equal(value, policy.state_dict()[name]) for name, value in expected.items())


def test_checkpoint_resume_uses_current_run_learning_rate(tmp_path) -> None:
    checkpoint = tmp_path / "prey.pt"
    source = PPOTrainer(
        ActorCritic(4, PREY_ACTION_SIZE, hidden_sizes=(8,)),
        PPOConfig(learning_rate=3e-4),
    )
    source.save_checkpoint(checkpoint)

    resumed = PPOTrainer(
        ActorCritic(4, PREY_ACTION_SIZE, hidden_sizes=(8,)),
        PPOConfig(learning_rate=3e-5),
    )
    resumed.load_checkpoint(checkpoint)

    assert {group["lr"] for group in resumed.optimizer.param_groups} == {3e-5}


def test_checkpoint_rejects_incompatible_fish_policy(tmp_path) -> None:
    checkpoint = tmp_path / "prey.pt"
    PPOTrainer(ActorCritic(4, PREY_ACTION_SIZE, hidden_sizes=(8,))).save_checkpoint(checkpoint)
    predator = PPOTrainer(ActorCritic(4, PREDATOR_ACTION_SIZE, hidden_sizes=(8,)))

    with pytest.raises(ValueError, match="architecture"):
        predator.load_checkpoint(checkpoint)
