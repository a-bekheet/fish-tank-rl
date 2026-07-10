from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .policy import ActorCritic, RecurrentActorCritic, RecurrentState
from .rollout import RecurrentRolloutBatch, RolloutBatch, RolloutStorage


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_gradient_norm: float = 0.5
    epochs: int = 10
    minibatch_size: int = 1024
    target_kl: float | None = 0.02

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or self.epochs <= 0 or self.minibatch_size <= 0:
            raise ValueError("learning rate, epochs, and minibatch size must be positive")
        if not 0 <= self.clip_ratio < 1 or not 0 <= self.value_clip_ratio < 1:
            raise ValueError("clip ratios must be in [0, 1)")
        if self.max_gradient_norm <= 0:
            raise ValueError("max_gradient_norm must be positive")


@dataclass(frozen=True)
class PPOMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    approximate_kl: float
    clip_fraction: float
    gradient_norm: float
    updates: int
    early_stopped: bool


class PPOTrainer:
    """Custom clipped PPO optimizer for one shared fish-type policy."""

    def __init__(
        self,
        policy: ActorCritic,
        config: PPOConfig | None = None,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.policy = policy
        self.config = config or PPOConfig()
        self.optimizer = optimizer or torch.optim.Adam(
            policy.parameters(), lr=self.config.learning_rate, eps=1e-5
        )
        self.update_count = 0

    def update(self, rollout: RolloutStorage | RolloutBatch) -> PPOMetrics:
        batch = rollout.batch() if isinstance(rollout, RolloutStorage) else rollout
        sample_count = batch.observations.shape[0]
        if sample_count == 0:
            raise ValueError("cannot update from an empty rollout")

        totals = torch.zeros(6, dtype=torch.float64)
        updates = 0
        early_stopped = False
        for _epoch in range(self.config.epochs):
            permutation = torch.randperm(sample_count, device=batch.observations.device)
            epoch_kls: list[float] = []
            for start in range(0, sample_count, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size]
                log_prob, entropy, values = self.policy.evaluate_actions(
                    batch.observations[indices],
                    batch.actions[indices],
                    batch.critic_observations[indices],
                )
                old_log_prob = batch.old_log_probs[indices]
                log_ratio = log_prob - old_log_prob
                ratio = log_ratio.exp()
                advantages = batch.advantages[indices]
                unclipped = ratio * advantages
                clipped = (
                    ratio.clamp(1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * advantages
                )
                policy_loss = -torch.minimum(unclipped, clipped).mean()

                old_values = batch.old_values[indices]
                returns = batch.returns[indices]
                clipped_values = old_values + (values - old_values).clamp(
                    -self.config.value_clip_ratio, self.config.value_clip_ratio
                )
                value_loss = (
                    0.5
                    * torch.maximum(
                        (values - returns).square(), (clipped_values - returns).square()
                    ).mean()
                )
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy_mean
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.max_gradient_norm
                )
                self.optimizer.step()

                with torch.no_grad():
                    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_ratio).float().mean()
                values_for_metrics = (
                    policy_loss.detach(),
                    value_loss.detach(),
                    entropy_mean.detach(),
                    approximate_kl.detach(),
                    clip_fraction.detach(),
                    gradient_norm.detach(),
                )
                totals += torch.tensor([float(value.cpu()) for value in values_for_metrics])
                epoch_kls.append(float(approximate_kl.cpu()))
                updates += 1

            if (
                self.config.target_kl is not None
                and epoch_kls
                and sum(epoch_kls) / len(epoch_kls) > self.config.target_kl
            ):
                early_stopped = True
                break

        self.update_count += 1
        means = (totals / updates).tolist()
        return PPOMetrics(*means, updates=updates, early_stopped=early_stopped)

    def save_checkpoint(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> None:
        """Atomically save model, optimizer, hyperparameters, and experiment metadata."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "ppo_config": asdict(self.config),
            "policy_config": {
                "observation_size": self.policy.observation_size,
                "action_size": self.policy.action_size,
                "critic_observation_size": self.policy.critic_observation_size,
                "hidden_sizes": self.policy.hidden_sizes,
            },
            "update_count": self.update_count,
            "metadata": metadata or {},
        }
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, destination)

    def load_checkpoint(
        self, path: str | Path, *, map_location: torch.device | str | None = None
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        expected = {
            "observation_size": self.policy.observation_size,
            "action_size": self.policy.action_size,
            "critic_observation_size": self.policy.critic_observation_size,
            "hidden_sizes": self.policy.hidden_sizes,
        }
        if payload.get("policy_config") != expected:
            raise ValueError("checkpoint policy architecture does not match the current policy")
        self.policy.load_state_dict(payload["policy_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        # Optimizer moments belong to the checkpoint, but the active run's
        # learning rate is an intentional scheduling choice.  PyTorch restores
        # the saved param-group learning rate along with the moments, so apply
        # the current configuration again after loading.
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = self.config.learning_rate
        self.update_count = int(payload.get("update_count", 0))
        return dict(payload.get("metadata", {}))


class RecurrentPPOTrainer:
    """Clipped PPO over complete, time-major per-agent sequences.

    Agent columns may be shuffled between minibatches, but their timesteps are
    never flattened or shuffled. ``minibatch_size`` is an approximate transition
    budget. No burn-in is needed because collection stores exact initial states.
    """

    def __init__(
        self,
        policy: RecurrentActorCritic,
        config: PPOConfig | None = None,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.policy = policy
        self.config = config or PPOConfig()
        self.optimizer = optimizer or torch.optim.Adam(
            policy.parameters(), lr=self.config.learning_rate, eps=1e-5
        )
        self.update_count = 0

    def update(self, rollout: RolloutStorage | RecurrentRolloutBatch) -> PPOMetrics:
        batch = rollout.recurrent_batch() if isinstance(rollout, RolloutStorage) else rollout
        horizon, _agent_count = batch.valid.shape
        if not bool(batch.valid.any()):
            raise ValueError("cannot update from an empty rollout")
        training_columns = self._training_sequence_columns(batch)
        training_count = training_columns.numel()
        sequences_per_minibatch = max(1, self.config.minibatch_size // horizon)
        totals = torch.zeros(6, dtype=torch.float64)
        updates = 0
        early_stopped = False
        for _epoch in range(self.config.epochs):
            # Capacity slots which were dead for the entire rollout have no loss
            # contribution.  Excluding them before shuffling avoids running both
            # GRUs over full-horizon zero-work sequences while retaining complete
            # time-major sequences, their exact initial states, and all reset masks.
            permutation = training_columns[
                torch.randperm(training_count, device=batch.observations.device)
            ]
            epoch_kls: list[float] = []
            for start in range(0, training_count, sequences_per_minibatch):
                indices = permutation[start : start + sequences_per_minibatch]
                valid = batch.valid[:, indices]
                # The default column selector makes this branch unreachable. It
                # remains useful to subclasses which profile the former sparse
                # capacity behavior without duplicating PPO's update logic.
                if not bool(valid.any()):
                    continue
                state = RecurrentState(
                    batch.initial_actor_state[indices], batch.initial_critic_state[indices]
                )
                log_prob, entropy, values = self.policy.evaluate_actions_sequence(
                    batch.observations[:, indices],
                    batch.actions[:, indices],
                    batch.critic_observations[:, indices],
                    state,
                    batch.continuation[:, indices],
                )
                old_log_prob = batch.old_log_probs[:, indices][valid]
                log_ratio = log_prob[valid] - old_log_prob
                ratio = log_ratio.exp()
                advantages = batch.advantages[:, indices][valid]
                unclipped = ratio * advantages
                clipped = (
                    ratio.clamp(1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * advantages
                )
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                old_values = batch.old_values[:, indices][valid]
                returns = batch.returns[:, indices][valid]
                values = values[valid]
                clipped_values = old_values + (values - old_values).clamp(
                    -self.config.value_clip_ratio, self.config.value_clip_ratio
                )
                value_loss = (
                    0.5
                    * torch.maximum(
                        (values - returns).square(), (clipped_values - returns).square()
                    ).mean()
                )
                entropy_mean = entropy[valid].mean()
                loss = (
                    policy_loss
                    + self.config.value_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy_mean
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.max_gradient_norm
                )
                self.optimizer.step()
                with torch.no_grad():
                    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_ratio).float().mean()
                metrics = (
                    policy_loss.detach(),
                    value_loss.detach(),
                    entropy_mean.detach(),
                    approximate_kl.detach(),
                    clip_fraction.detach(),
                    gradient_norm.detach(),
                )
                totals += torch.tensor([float(value.cpu()) for value in metrics])
                epoch_kls.append(float(approximate_kl.cpu()))
                updates += 1
            if (
                self.config.target_kl is not None
                and epoch_kls
                and sum(epoch_kls) / len(epoch_kls) > self.config.target_kl
            ):
                early_stopped = True
                break
        self.update_count += 1
        means = (totals / updates).tolist()
        return PPOMetrics(*means, updates=updates, early_stopped=early_stopped)

    def _training_sequence_columns(self, batch: RecurrentRolloutBatch) -> torch.Tensor:
        """Return columns with at least one valid transition."""
        return torch.nonzero(batch.valid.any(dim=0), as_tuple=False).squeeze(-1)

    def _policy_config(self) -> dict[str, Any]:
        return {
            "policy_type": "recurrent_gru",
            "observation_size": self.policy.observation_size,
            "action_size": self.policy.action_size,
            "critic_observation_size": self.policy.critic_observation_size,
            "hidden_size": self.policy.hidden_size,
            "encoder_size": self.policy.encoder_size,
        }

    def save_checkpoint(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "ppo_config": asdict(self.config),
            "policy_config": self._policy_config(),
            "update_count": self.update_count,
            "metadata": metadata or {},
        }
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, destination)

    def load_checkpoint(
        self, path: str | Path, *, map_location: torch.device | str | None = None
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        if payload.get("policy_config") != self._policy_config():
            raise ValueError("checkpoint policy architecture does not match the current policy")
        self.policy.load_state_dict(payload["policy_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = self.config.learning_rate
        self.update_count = int(payload.get("update_count", 0))
        return dict(payload.get("metadata", {}))
