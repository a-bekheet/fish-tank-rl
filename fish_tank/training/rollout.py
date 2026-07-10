from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RolloutBatch:
    observations: Tensor
    critic_observations: Tensor
    actions: Tensor
    old_log_probs: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor


@dataclass(frozen=True)
class RecurrentRolloutBatch:
    """Time-major full-agent sequences used by recurrent PPO."""

    observations: Tensor
    critic_observations: Tensor
    actions: Tensor
    old_log_probs: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor
    valid: Tensor
    continuation: Tensor
    initial_actor_state: Tensor
    initial_critic_state: Tensor


class RolloutStorage:
    """Fixed-size on-policy storage with agent-death and episode-boundary semantics."""

    def __init__(
        self,
        horizon: int,
        agents: int,
        observation_size: int,
        action_size: int,
        *,
        critic_observation_size: int | None = None,
        device: torch.device | str = "cpu",
        recurrent_hidden_size: int | None = None,
    ) -> None:
        if min(horizon, agents, observation_size, action_size) <= 0:
            raise ValueError("all rollout dimensions must be positive")
        critic_size = critic_observation_size or observation_size
        shape = (horizon, agents)
        options = {"device": device, "dtype": torch.float32}
        self.observations = torch.empty((*shape, observation_size), **options)
        self.critic_observations = torch.empty((*shape, critic_size), **options)
        self.actions = torch.empty((*shape, action_size), **options)
        self.log_probs = torch.empty(shape, **options)
        self.rewards = torch.empty(shape, **options)
        self.values = torch.empty(shape, **options)
        self.next_values = torch.empty(shape, **options)
        self.alive = torch.empty(shape, device=device, dtype=torch.bool)
        self.next_alive = torch.empty(shape, device=device, dtype=torch.bool)
        self.episode_end = torch.empty(shape, device=device, dtype=torch.bool)
        self.terminated = torch.empty(shape, device=device, dtype=torch.bool)
        self.advantages = torch.empty(shape, **options)
        self.returns = torch.empty(shape, **options)
        self.horizon = horizon
        self.agents = agents
        self.position = 0
        self.ready = False
        self.recurrent_hidden_size = recurrent_hidden_size
        if recurrent_hidden_size is not None:
            if recurrent_hidden_size <= 0:
                raise ValueError("recurrent_hidden_size must be positive")
            self.actor_states = torch.empty((*shape, recurrent_hidden_size), **options)
            self.critic_states = torch.empty((*shape, recurrent_hidden_size), **options)
        else:
            self.actor_states = None
            self.critic_states = None

    def add(
        self,
        *,
        observations: Tensor,
        critic_observations: Tensor,
        actions: Tensor,
        log_probs: Tensor,
        rewards: Tensor,
        values: Tensor,
        next_values: Tensor,
        alive: Tensor,
        next_alive: Tensor,
        episode_end: Tensor | bool,
        terminated: Tensor | bool,
        actor_state: Tensor | None = None,
        critic_state: Tensor | None = None,
    ) -> None:
        if self.position >= self.horizon:
            raise RuntimeError("rollout is full")
        index = self.position
        fields = (
            (self.observations[index], observations),
            (self.critic_observations[index], critic_observations),
            (self.actions[index], actions),
            (self.log_probs[index], log_probs),
            (self.rewards[index], rewards),
            (self.values[index], values),
            (self.next_values[index], next_values),
            (self.alive[index], alive),
            (self.next_alive[index], next_alive),
        )
        for destination, source in fields:
            destination.copy_(
                torch.as_tensor(source, device=destination.device, dtype=destination.dtype)
            )
        if self.actor_states is not None and self.critic_states is not None:
            if actor_state is None or critic_state is None:
                raise ValueError("recurrent storage requires actor and critic state")
            self.actor_states[index].copy_(actor_state)
            self.critic_states[index].copy_(critic_state)
        elif actor_state is not None or critic_state is not None:
            raise ValueError("non-recurrent storage cannot store recurrent state")
        self.episode_end[index].fill_(episode_end) if isinstance(
            episode_end, bool
        ) else self.episode_end[index].copy_(episode_end)
        self.terminated[index].fill_(terminated) if isinstance(
            terminated, bool
        ) else self.terminated[index].copy_(terminated)
        self.position += 1
        self.ready = False

    def compute_returns_and_advantages(self, gamma: float, gae_lambda: float) -> None:
        if self.position != self.horizon:
            raise RuntimeError("rollout must be full before computing advantages")
        if not 0.0 <= gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")

        gae = torch.zeros(self.agents, device=self.rewards.device)
        for step in reversed(range(self.horizon)):
            # True termination and individual death do not bootstrap. A time-limit
            # truncation may bootstrap next_values, but never propagates GAE into a reset episode.
            bootstrap = self.next_alive[step] & ~self.terminated[step]
            delta = (
                self.rewards[step]
                + gamma * self.next_values[step] * bootstrap.float()
                - self.values[step]
            )
            continuation = self.alive[step] & self.next_alive[step] & ~self.episode_end[step]
            gae = delta + gamma * gae_lambda * continuation.float() * gae
            self.advantages[step] = torch.where(self.alive[step], gae, 0.0)
        self.returns.copy_(self.advantages + self.values)
        self.ready = True

    def batch(self, *, normalize_advantages: bool = True) -> RolloutBatch:
        if not self.ready:
            raise RuntimeError("compute advantages before requesting a batch")
        valid = self.alive.flatten()
        advantages = self.advantages.flatten()[valid]
        if normalize_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return RolloutBatch(
            observations=self.observations.flatten(0, 1)[valid],
            critic_observations=self.critic_observations.flatten(0, 1)[valid],
            actions=self.actions.flatten(0, 1)[valid],
            old_log_probs=self.log_probs.flatten()[valid],
            old_values=self.values.flatten()[valid],
            advantages=advantages,
            returns=self.returns.flatten()[valid],
        )

    def recurrent_batch(self, *, normalize_advantages: bool = True) -> RecurrentRolloutBatch:
        """Return full time-major sequences; no burn-in is required.

        Every sequence starts from the exact hidden state saved by the collector,
        including state carried across rollout boundaries. Agents may be shuffled
        as sequence columns, but timesteps are never flattened or shuffled.
        """
        if not self.ready:
            raise RuntimeError("compute advantages before requesting a batch")
        if self.actor_states is None or self.critic_states is None:
            raise RuntimeError("rollout was not configured for a recurrent policy")
        advantages = self.advantages.clone()
        valid = self.alive
        selected = advantages[valid]
        if normalize_advantages and selected.numel() > 1:
            advantages[valid] = (selected - selected.mean()) / (selected.std(unbiased=False) + 1e-8)
        return RecurrentRolloutBatch(
            observations=self.observations,
            critic_observations=self.critic_observations,
            actions=self.actions,
            old_log_probs=self.log_probs,
            old_values=self.values,
            advantages=advantages,
            returns=self.returns,
            valid=valid,
            continuation=self.alive & self.next_alive & ~self.episode_end,
            initial_actor_state=self.actor_states[0],
            initial_critic_state=self.critic_states[0],
        )

    def reset(self) -> None:
        self.position = 0
        self.ready = False
