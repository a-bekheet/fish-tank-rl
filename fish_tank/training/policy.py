from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Normal


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
ACTION_EPSILON = 1e-6


def _mlp(input_size: int, hidden_sizes: Sequence[int], output_size: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_size
    for size in hidden_sizes:
        layers.extend((nn.Linear(previous, size), nn.Tanh()))
        previous = size
    layers.append(nn.Linear(previous, output_size))
    return nn.Sequential(*layers)


def _orthogonal_init(module: nn.Module, gain: float = 2**0.5) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.zeros_(module.bias)


@dataclass(frozen=True)
class PolicyOutput:
    actions: Tensor
    log_prob: Tensor
    value: Tensor
    entropy: Tensor


@dataclass(frozen=True)
class RecurrentState:
    """Per-agent actor and critic GRU state (without a GRU layer dimension)."""

    actor: Tensor
    critic: Tensor

    def masked(self, keep: Tensor) -> RecurrentState:
        mask = keep.to(dtype=self.actor.dtype).unsqueeze(-1)
        return RecurrentState(self.actor * mask, self.critic * mask)


@dataclass(frozen=True)
class RecurrentPolicyOutput(PolicyOutput):
    state: RecurrentState


class ActorCritic(nn.Module):
    """Shared Gaussian actor with a local or centralized value function.

    Actors always receive only their per-agent observation. The critic may receive a
    different-sized centralized observation, preserving decentralized execution.
    Actions are sampled in unconstrained space and transformed through ``tanh``.
    """

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        *,
        critic_observation_size: int | None = None,
        hidden_sizes: Sequence[int] = (256, 256),
        initial_log_std: float = -0.5,
    ) -> None:
        super().__init__()
        if observation_size <= 0 or action_size <= 0:
            raise ValueError("observation_size and action_size must be positive")
        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive values")

        self.observation_size = observation_size
        self.action_size = action_size
        self.critic_observation_size = critic_observation_size or observation_size
        self.hidden_sizes = tuple(hidden_sizes)

        self.actor = _mlp(observation_size, hidden_sizes, action_size)
        self.critic = _mlp(self.critic_observation_size, hidden_sizes, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), initial_log_std))
        self.actor.apply(_orthogonal_init)
        self.critic.apply(_orthogonal_init)
        # Small policy output initialization prevents saturated actions at startup.
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def _distribution(self, observations: Tensor) -> Normal:
        mean = self.actor(observations)
        log_std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).expand_as(mean)
        return Normal(mean, log_std.exp())

    @staticmethod
    def _squashed_log_prob(distribution: Normal, raw_actions: Tensor, actions: Tensor) -> Tensor:
        correction = torch.log(1.0 - actions.square() + ACTION_EPSILON)
        return (distribution.log_prob(raw_actions) - correction).sum(dim=-1)

    def value(self, critic_observations: Tensor) -> Tensor:
        return self.critic(critic_observations).squeeze(-1)

    def act(
        self,
        observations: Tensor,
        critic_observations: Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> PolicyOutput:
        critic_observations = observations if critic_observations is None else critic_observations
        distribution = self._distribution(observations)
        raw_actions = distribution.mean if deterministic else distribution.rsample()
        actions = raw_actions.tanh()
        log_prob = self._squashed_log_prob(distribution, raw_actions, actions)
        # Base entropy is a stable Monte-Carlo-free exploration diagnostic. PPO's
        # likelihood ratio still uses the exact tanh Jacobian above.
        entropy = distribution.entropy().sum(dim=-1)
        return PolicyOutput(actions, log_prob, self.value(critic_observations), entropy)

    def evaluate_actions(
        self,
        observations: Tensor,
        actions: Tensor,
        critic_observations: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        critic_observations = observations if critic_observations is None else critic_observations
        distribution = self._distribution(observations)
        bounded = actions.clamp(-1.0 + ACTION_EPSILON, 1.0 - ACTION_EPSILON)
        raw_actions = torch.atanh(bounded)
        log_prob = self._squashed_log_prob(distribution, raw_actions, bounded)
        entropy = distribution.entropy().sum(dim=-1)
        return log_prob, entropy, self.value(critic_observations)

    def forward(
        self, observations: Tensor, critic_observations: Tensor | None = None
    ) -> PolicyOutput:
        """Alias for stochastic ``act``; leaves room for recurrent state later."""
        return self.act(observations, critic_observations)


class RecurrentActorCritic(nn.Module):
    """Shared recurrent actor-critic with independent per-agent GRU state.

    The actor remains decentralized. The critic has its own recurrent state and may
    consume centralized observations. Hidden tensors use ``[agents, hidden]`` so a
    collector can mask individual fish without coupling their histories.
    """

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        *,
        critic_observation_size: int | None = None,
        hidden_size: int = 128,
        encoder_size: int = 128,
        initial_log_std: float = -0.5,
    ) -> None:
        super().__init__()
        if min(observation_size, action_size, hidden_size, encoder_size) <= 0:
            raise ValueError("recurrent policy dimensions must be positive")
        self.observation_size = observation_size
        self.action_size = action_size
        self.critic_observation_size = critic_observation_size or observation_size
        self.hidden_size = hidden_size
        self.encoder_size = encoder_size

        self.actor_encoder = nn.Sequential(nn.Linear(observation_size, encoder_size), nn.Tanh())
        self.critic_encoder = nn.Sequential(
            nn.Linear(self.critic_observation_size, encoder_size), nn.Tanh()
        )
        self.actor_gru = nn.GRUCell(encoder_size, hidden_size)
        self.critic_gru = nn.GRUCell(encoder_size, hidden_size)
        self.actor_head = nn.Linear(hidden_size, action_size)
        self.critic_head = nn.Linear(hidden_size, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), initial_log_std))
        self.apply(_orthogonal_init)
        nn.init.orthogonal_(self.actor_head.weight, 0.01)
        nn.init.orthogonal_(self.critic_head.weight, 1.0)

    def initial_state(
        self, agents: int, *, device: torch.device | str | None = None
    ) -> RecurrentState:
        if agents <= 0:
            raise ValueError("agents must be positive")
        parameter = next(self.parameters())
        options = {"device": device or parameter.device, "dtype": parameter.dtype}
        return RecurrentState(
            torch.zeros((agents, self.hidden_size), **options),
            torch.zeros((agents, self.hidden_size), **options),
        )

    def _step_features(
        self, observations: Tensor, critic_observations: Tensor, state: RecurrentState
    ) -> tuple[Tensor, Tensor, RecurrentState]:
        actor_state = self.actor_gru(self.actor_encoder(observations), state.actor)
        critic_state = self.critic_gru(self.critic_encoder(critic_observations), state.critic)
        return actor_state, critic_state, RecurrentState(actor_state, critic_state)

    def act(
        self,
        observations: Tensor,
        critic_observations: Tensor | None = None,
        state: RecurrentState | None = None,
        *,
        deterministic: bool = False,
    ) -> RecurrentPolicyOutput:
        critic_observations = observations if critic_observations is None else critic_observations
        state = (
            self.initial_state(observations.shape[0], device=observations.device)
            if state is None
            else state
        )
        actor_state, critic_state, next_state = self._step_features(
            observations, critic_observations, state
        )
        mean = self.actor_head(actor_state)
        distribution = Normal(
            mean, self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).expand_as(mean).exp()
        )
        raw_actions = distribution.mean if deterministic else distribution.rsample()
        actions = raw_actions.tanh()
        log_prob = ActorCritic._squashed_log_prob(distribution, raw_actions, actions)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.critic_head(critic_state).squeeze(-1)
        return RecurrentPolicyOutput(actions, log_prob, value, entropy, next_state)

    def value(self, critic_observations: Tensor, state: RecurrentState | None = None) -> Tensor:
        state = (
            self.initial_state(critic_observations.shape[0], device=critic_observations.device)
            if state is None
            else state
        )
        critic_state = self.critic_gru(self.critic_encoder(critic_observations), state.critic)
        return self.critic_head(critic_state).squeeze(-1)

    def evaluate_actions_sequence(
        self,
        observations: Tensor,
        actions: Tensor,
        critic_observations: Tensor,
        initial_state: RecurrentState,
        continuation: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate a time-major sequence without destroying temporal order.

        ``continuation[t]`` controls whether state produced at timestep ``t`` may
        flow into ``t + 1``. Death and episode boundaries therefore reset exactly
        the affected agent before the next observation.
        """
        state = initial_state
        log_probs: list[Tensor] = []
        entropies: list[Tensor] = []
        values: list[Tensor] = []
        for step in range(observations.shape[0]):
            actor_state, critic_state, next_state = self._step_features(
                observations[step], critic_observations[step], state
            )
            mean = self.actor_head(actor_state)
            distribution = Normal(
                mean, self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).expand_as(mean).exp()
            )
            bounded = actions[step].clamp(-1.0 + ACTION_EPSILON, 1.0 - ACTION_EPSILON)
            raw = torch.atanh(bounded)
            log_probs.append(ActorCritic._squashed_log_prob(distribution, raw, bounded))
            entropies.append(distribution.entropy().sum(dim=-1))
            values.append(self.critic_head(critic_state).squeeze(-1))
            state = next_state.masked(continuation[step])
        return torch.stack(log_probs), torch.stack(entropies), torch.stack(values)

    def forward(
        self,
        observations: Tensor,
        critic_observations: Tensor | None = None,
        state: RecurrentState | None = None,
    ) -> RecurrentPolicyOutput:
        return self.act(observations, critic_observations, state)
