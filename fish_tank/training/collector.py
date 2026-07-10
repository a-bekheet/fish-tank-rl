from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from ..schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE, SELF_FEATURE_SIZE, StepResult
from ..vector_env import BatchedStepResult
from .policy import ActorCritic, RecurrentActorCritic, RecurrentState
from .rollout import RolloutStorage


# Two population fractions followed by the mean observable self state for each species.
# This is deliberately permutation invariant and independent of population capacity.
CENTRALIZED_FEATURE_SIZE = 2 + 2 * SELF_FEATURE_SIZE


class VectorEnvironment(Protocol):
    num_environments: int

    def reset(self, seeds: list[int]) -> BatchedStepResult: ...

    def step(
        self,
        prey_actions: NDArray[np.float32],
        predator_actions: NDArray[np.float32],
    ) -> BatchedStepResult: ...

    def reset_at(self, indexes: list[int], seeds: list[int]) -> dict[int, StepResult]: ...


@dataclass(frozen=True, slots=True)
class CollectionMetrics:
    steps: int
    completed_episodes: int
    food_consumed: int
    captures: int
    failed_attacks: int
    prey_births: int
    predator_births: int
    final_prey_alive: float
    final_predator_alive: float
    mean_prey_alive: float
    mean_predator_alive: float
    mean_prey_reward: float
    mean_predator_reward: float


@dataclass(frozen=True, slots=True)
class CollectedRollouts:
    prey: RolloutStorage
    predators: RolloutStorage
    metrics: CollectionMetrics


def aggregate_centralized_features(result: BatchedStepResult) -> NDArray[np.float32]:
    """Build compact, permutation-invariant ecosystem features for a central critic."""
    prey_alive = result.prey_alive
    predator_alive = result.predator_alive
    features = np.zeros((prey_alive.shape[0], CENTRALIZED_FEATURE_SIZE), dtype=np.float32)
    features[:, 0] = prey_alive.mean(axis=1)
    features[:, 1] = predator_alive.mean(axis=1)
    for environment in range(prey_alive.shape[0]):
        if np.any(prey_alive[environment]):
            features[environment, 2 : 2 + SELF_FEATURE_SIZE] = result.prey_observations[
                environment, prey_alive[environment], :SELF_FEATURE_SIZE
            ].mean(axis=0)
        if np.any(predator_alive[environment]):
            features[environment, 2 + SELF_FEATURE_SIZE :] = result.predator_observations[
                environment, predator_alive[environment], :SELF_FEATURE_SIZE
            ].mean(axis=0)
    return features


def centralized_observations(
    observations: NDArray[np.float32], result: BatchedStepResult
) -> NDArray[np.float32]:
    aggregate = aggregate_centralized_features(result)
    repeated = np.broadcast_to(
        aggregate[:, None, :], (*observations.shape[:2], aggregate.shape[-1])
    )
    return np.concatenate((observations, repeated), axis=-1, dtype=np.float32)


class RolloutCollector:
    """Collect fixed shared-policy rollouts from a serial or process vector environment."""

    def __init__(
        self,
        environment: VectorEnvironment,
        prey_policy: ActorCritic | RecurrentActorCritic,
        predator_policy: ActorCritic | RecurrentActorCritic,
        *,
        horizon: int,
        seed: int,
        device: torch.device | str = "cpu",
    ) -> None:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        self.environment = environment
        self.prey_policy = prey_policy
        self.predator_policy = predator_policy
        self.horizon = horizon
        self.device = torch.device(device)
        self._next_seed = seed
        self.state = environment.reset(self._take_seeds(environment.num_environments))

        prey_capacity = self.state.prey_observations.shape[1]
        predator_capacity = self.state.predator_observations.shape[1]
        self.prey_state = (
            prey_policy.initial_state(
                environment.num_environments * prey_capacity, device=self.device
            )
            if isinstance(prey_policy, RecurrentActorCritic)
            else None
        )
        self.predator_state = (
            predator_policy.initial_state(
                environment.num_environments * predator_capacity, device=self.device
            )
            if isinstance(predator_policy, RecurrentActorCritic)
            else None
        )
        observation_size = self.state.prey_observations.shape[2]
        expected_critic_size = observation_size + CENTRALIZED_FEATURE_SIZE
        for name, policy, action_size in (
            ("prey", prey_policy, PREY_ACTION_SIZE),
            ("predator", predator_policy, PREDATOR_ACTION_SIZE),
        ):
            if policy.observation_size != observation_size:
                raise ValueError(f"{name} policy observation size does not match environment")
            if policy.action_size != action_size:
                raise ValueError(f"{name} policy action size does not match environment")
            if policy.critic_observation_size != expected_critic_size:
                raise ValueError(f"{name} policy critic input must include centralized features")

        self.prey_rollout = RolloutStorage(
            horizon,
            environment.num_environments * prey_capacity,
            observation_size,
            PREY_ACTION_SIZE,
            critic_observation_size=expected_critic_size,
            device=self.device,
            recurrent_hidden_size=(
                prey_policy.hidden_size if isinstance(prey_policy, RecurrentActorCritic) else None
            ),
        )
        self.predator_rollout = RolloutStorage(
            horizon,
            environment.num_environments * predator_capacity,
            observation_size,
            PREDATOR_ACTION_SIZE,
            critic_observation_size=expected_critic_size,
            device=self.device,
            recurrent_hidden_size=(
                predator_policy.hidden_size
                if isinstance(predator_policy, RecurrentActorCritic)
                else None
            ),
        )

    def _take_seeds(self, count: int) -> list[int]:
        seeds = list(range(self._next_seed, self._next_seed + count))
        self._next_seed += count
        return seeds

    def collect(self, *, gamma: float, gae_lambda: float) -> CollectedRollouts:
        self.prey_rollout.reset()
        self.predator_rollout.reset()
        completed = food = captures = failed = prey_births = predator_births = 0
        prey_alive_sum = predator_alive_sum = 0
        final_prey_alive = final_predator_alive = 0.0
        population_samples = 0
        prey_reward_sum = predator_reward_sum = 0.0
        prey_reward_count = predator_reward_count = 0

        for _ in range(self.horizon):
            current = self.state
            prey_data = self._act(
                self.prey_policy,
                current.prey_observations,
                current,
                current.prey_alive,
                self.prey_state,
            )
            predator_data = self._act(
                self.predator_policy,
                current.predator_observations,
                current,
                current.predator_alive,
                self.predator_state,
            )
            next_state = self.environment.step(prey_data[0], predator_data[0])

            next_prey_critic = centralized_observations(next_state.prey_observations, next_state)
            next_predator_critic = centralized_observations(
                next_state.predator_observations, next_state
            )
            episode_end = next_state.terminated | next_state.truncated
            terminated = next_state.terminated
            prey_continuation = self._continuation_mask(
                current.prey_alive, next_state.prey_alive, episode_end
            )
            predator_continuation = self._continuation_mask(
                current.predator_alive, next_state.predator_alive, episode_end
            )
            # A slot born during step did not own the recurrent transition made
            # from the prior empty observation. Masking on both sides makes its
            # first observation start from the policy's exact zero state.
            self.prey_state = self._masked_state(prey_data[7], prey_continuation)
            self.predator_state = self._masked_state(predator_data[7], predator_continuation)
            with torch.no_grad():
                next_prey_values = self._next_values(
                    self.prey_policy, next_prey_critic, self.prey_state
                )
                next_predator_values = self._next_values(
                    self.predator_policy, next_predator_critic, self.predator_state
                )
            self._store(
                self.prey_rollout,
                prey_data,
                next_state.prey_rewards,
                next_prey_values,
                current.prey_alive,
                next_state.prey_alive,
                episode_end,
                terminated,
            )
            self._store(
                self.predator_rollout,
                predator_data,
                next_state.predator_rewards,
                next_predator_values,
                current.predator_alive,
                next_state.predator_alive,
                episode_end,
                terminated,
            )

            prey_reward_sum += float(next_state.prey_rewards[current.prey_alive].sum())
            predator_reward_sum += float(next_state.predator_rewards[current.predator_alive].sum())
            prey_reward_count += int(current.prey_alive.sum())
            predator_reward_count += int(current.predator_alive.sum())

            for previous_info, next_info in zip(current.info, next_state.info, strict=True):
                food += int(next_info["food_consumed"]) - int(previous_info["food_consumed"])
                captures += int(next_info["captures"]) - int(previous_info["captures"])
                failed += int(next_info["failed_attacks"]) - int(previous_info["failed_attacks"])
                prey_births += int(next_info["prey_births"]) - int(previous_info["prey_births"])
                predator_births += int(next_info["predator_births"]) - int(
                    previous_info["predator_births"]
                )
            next_prey_alive = [int(info["prey_alive"]) for info in next_state.info]
            next_predator_alive = [int(info["predators_alive"]) for info in next_state.info]
            prey_alive_sum += sum(next_prey_alive)
            predator_alive_sum += sum(next_predator_alive)
            population_samples += len(next_state.info)
            final_prey_alive = float(np.mean(next_prey_alive))
            final_predator_alive = float(np.mean(next_predator_alive))

            ended = np.flatnonzero(episode_end).tolist()
            completed += len(ended)
            if ended:
                resets = self.environment.reset_at(ended, self._take_seeds(len(ended)))
                for index, reset in resets.items():
                    self._replace_state(next_state, index, reset)
            self.state = next_state

        self.prey_rollout.compute_returns_and_advantages(gamma, gae_lambda)
        self.predator_rollout.compute_returns_and_advantages(gamma, gae_lambda)
        return CollectedRollouts(
            self.prey_rollout,
            self.predator_rollout,
            CollectionMetrics(
                steps=self.horizon * self.environment.num_environments,
                completed_episodes=completed,
                food_consumed=food,
                captures=captures,
                failed_attacks=failed,
                prey_births=prey_births,
                predator_births=predator_births,
                final_prey_alive=final_prey_alive,
                final_predator_alive=final_predator_alive,
                mean_prey_alive=prey_alive_sum / max(population_samples, 1),
                mean_predator_alive=predator_alive_sum / max(population_samples, 1),
                mean_prey_reward=prey_reward_sum / max(prey_reward_count, 1),
                mean_predator_reward=predator_reward_sum / max(predator_reward_count, 1),
            ),
        )

    def _act(
        self,
        policy: ActorCritic | RecurrentActorCritic,
        observations: NDArray[np.float32],
        result: BatchedStepResult,
        alive: NDArray[np.bool_],
        state: RecurrentState | None,
    ) -> tuple[Any, ...]:
        observation_tensor = self._tensor_flat(observations)
        critic_tensor = self._tensor_flat(centralized_observations(observations, result))
        with torch.no_grad():
            if isinstance(policy, RecurrentActorCritic):
                if state is None:
                    raise RuntimeError("recurrent policy state was not initialized")
                output = policy.act(observation_tensor, critic_tensor, state)
                actor_state = state.actor
                critic_state = state.critic
                next_state: RecurrentState | None = output.state
            else:
                output = policy.act(observation_tensor, critic_tensor)
                actor_state = critic_state = next_state = None
        actions = output.actions.reshape(*observations.shape[:2], policy.action_size).cpu().numpy()
        actions[~alive] = 0.0
        return (
            actions.astype(np.float32),
            observation_tensor,
            critic_tensor,
            output.log_prob,
            output.value,
            actor_state,
            critic_state,
            next_state,
        )

    def _next_values(
        self,
        policy: ActorCritic | RecurrentActorCritic,
        critic_observations: NDArray[np.float32],
        state: RecurrentState | None,
    ) -> torch.Tensor:
        critic_tensor = self._tensor_flat(critic_observations)
        if isinstance(policy, RecurrentActorCritic):
            if state is None:
                raise RuntimeError("recurrent next state is missing")
            return policy.value(critic_tensor, state)
        return policy.value(critic_tensor)

    def _continuation_mask(
        self,
        current_alive: NDArray[np.bool_],
        next_alive: NDArray[np.bool_],
        episode_end: NDArray[np.bool_],
    ) -> torch.Tensor:
        keep = current_alive & next_alive & ~episode_end[:, None]
        return self._tensor_flat(keep[..., None]).squeeze(-1)

    @staticmethod
    def _masked_state(
        state: RecurrentState | None, continuation: torch.Tensor
    ) -> RecurrentState | None:
        return None if state is None else state.masked(continuation)

    def _tensor_flat(self, values: NDArray[np.float32]) -> torch.Tensor:
        return torch.as_tensor(values, device=self.device, dtype=torch.float32).flatten(0, 1)

    def _store(
        self,
        storage: RolloutStorage,
        policy_data: tuple[Any, ...],
        rewards: NDArray[np.float32],
        next_values: torch.Tensor,
        alive: NDArray[np.bool_],
        next_alive: NDArray[np.bool_],
        episode_end: NDArray[np.bool_],
        terminated: NDArray[np.bool_],
    ) -> None:
        (
            actions,
            observations,
            critic_observations,
            log_probs,
            values,
            actor_state,
            critic_state,
            _next_state,
        ) = policy_data
        capacity = alive.shape[1]
        storage.add(
            observations=observations,
            critic_observations=critic_observations,
            actions=self._tensor_flat(actions),
            log_probs=log_probs,
            rewards=self._tensor_flat(rewards[..., None]).squeeze(-1),
            values=values,
            next_values=next_values,
            alive=self._tensor_flat(alive[..., None]).squeeze(-1),
            next_alive=self._tensor_flat(next_alive[..., None]).squeeze(-1),
            episode_end=torch.as_tensor(
                np.repeat(episode_end, capacity), device=self.device, dtype=torch.bool
            ),
            terminated=torch.as_tensor(
                np.repeat(terminated, capacity), device=self.device, dtype=torch.bool
            ),
            actor_state=actor_state,
            critic_state=critic_state,
        )

    @staticmethod
    def _replace_state(state: BatchedStepResult, index: int, reset: StepResult) -> None:
        for name in (
            "prey_observations",
            "predator_observations",
            "prey_rewards",
            "predator_rewards",
            "prey_alive",
            "predator_alive",
            "prey_died",
            "predator_died",
        ):
            getattr(state, name)[index] = getattr(reset, name)
        state.terminated[index] = reset.terminated
        state.truncated[index] = reset.truncated
        state.info[index] = dict(reset.info)
