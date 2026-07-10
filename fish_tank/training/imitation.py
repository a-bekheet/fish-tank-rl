from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..baselines import LocalHeuristicPolicyPair, PrivilegedHeuristicPolicyPair
from ..config import EnvironmentConfig
from ..environment import FishTankEnvironment
from ..schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from .collector import CENTRALIZED_FEATURE_SIZE
from .policy import LOG_STD_MAX, LOG_STD_MIN, ActorCritic
from .ppo import PPOConfig, PPOTrainer

Species = Literal["prey", "predator"]
ExpertKind = Literal["local", "privileged"]


@dataclass(frozen=True, slots=True)
class ExpertDataset:
    """Alive-agent local observations paired with privileged expert actions."""

    observations: NDArray[np.float32]
    actions: NDArray[np.float32]

    def __post_init__(self) -> None:
        if self.observations.ndim != 2 or self.actions.ndim != 2:
            raise ValueError("expert observations and actions must be matrices")
        if self.observations.shape[0] != self.actions.shape[0]:
            raise ValueError("expert observation and action counts must match")

    def __len__(self) -> int:
        return self.observations.shape[0]


@dataclass(frozen=True, slots=True)
class ImitationMetrics:
    species: Species
    samples: int
    training_samples: int
    validation_samples: int
    initial_training_mse: float
    final_training_mse: float
    initial_validation_mse: float
    final_validation_mse: float
    expert_positive_attacks: int
    expert_positive_attack_fraction: float
    validation_positive_attacks: int
    initial_positive_attack_output: float | None
    final_positive_attack_output: float | None
    final_positive_attack_recall: float | None


def collect_expert_datasets(
    config: EnvironmentConfig,
    *,
    steps: int,
    environments: int,
    seed: int,
    expert: ExpertKind = "local",
) -> dict[Species, ExpertDataset]:
    """Collect heuristic demonstrations, excluding all inactive capacity slots.

    The default expert is observation-respecting, so its labels are a
    deterministic function of information available to the cloned actor.
    ``privileged`` is retained for reproducing older experiments.
    """
    if steps <= 0 or environments <= 0:
        raise ValueError("steps and environments must be positive")
    if expert not in ("local", "privileged"):
        raise ValueError(f"unknown imitation expert: {expert}")
    worlds = [FishTankEnvironment(config) for _ in range(environments)]
    states = [world.reset(seed=seed + index) for index, world in enumerate(worlds)]
    experts = [
        (
            LocalHeuristicPolicyPair.seeded(seed + index)
            if expert == "local"
            else PrivilegedHeuristicPolicyPair()
        )
        for index in range(environments)
    ]
    observations: dict[Species, list[NDArray[np.float32]]] = {
        "prey": [],
        "predator": [],
    }
    actions: dict[Species, list[NDArray[np.float32]]] = {"prey": [], "predator": []}
    next_seed = seed + environments

    for _ in range(steps):
        for index, (world, expert) in enumerate(zip(worlds, experts, strict=True)):
            state = states[index]
            prey_actions, predator_actions = expert.act(world)
            if np.any(state.prey_alive):
                observations["prey"].append(state.prey_observations[state.prey_alive].copy())
                actions["prey"].append(prey_actions[state.prey_alive].copy())
            if np.any(state.predator_alive):
                observations["predator"].append(
                    state.predator_observations[state.predator_alive].copy()
                )
                actions["predator"].append(predator_actions[state.predator_alive].copy())
            next_state = world.step(prey_actions, predator_actions)
            if next_state.terminated or next_state.truncated:
                next_state = world.reset(seed=next_seed)
                next_seed += 1
            states[index] = next_state

    observation_size = states[0].prey_observations.shape[-1]
    result: dict[Species, ExpertDataset] = {}
    for species, action_size in (
        ("prey", PREY_ACTION_SIZE),
        ("predator", PREDATOR_ACTION_SIZE),
    ):
        if observations[species]:
            species_observations = np.concatenate(observations[species]).astype(
                np.float32, copy=False
            )
            species_actions = np.concatenate(actions[species]).astype(np.float32, copy=False)
        else:
            species_observations = np.empty((0, observation_size), dtype=np.float32)
            species_actions = np.empty((0, action_size), dtype=np.float32)
        result[species] = ExpertDataset(species_observations, species_actions)
    return result


def _mse(policy: ActorCritic, observations: Tensor, actions: Tensor) -> float:
    with torch.no_grad():
        prediction = policy.actor(observations).tanh()
        return float(torch.mean((prediction - actions).square()).cpu())


def _split_indexes(
    actions: Tensor,
    *,
    species: Species,
    validation_fraction: float,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Stratify sparse predator attacks when enough positives exist for both splits."""
    if species != "predator":
        permutation = torch.randperm(actions.shape[0], generator=generator, device=actions.device)
        validation_count = max(1, round(actions.shape[0] * validation_fraction))
        validation_count = min(validation_count, actions.shape[0] - 1)
        return permutation[validation_count:], permutation[:validation_count]

    positive = torch.nonzero(actions[:, 3] > 0.5, as_tuple=False).flatten()
    negative = torch.nonzero(actions[:, 3] <= 0.5, as_tuple=False).flatten()
    positive = positive[
        torch.randperm(positive.numel(), generator=generator, device=actions.device)
    ]
    negative = negative[
        torch.randperm(negative.numel(), generator=generator, device=actions.device)
    ]
    positive_validation = (
        min(max(1, round(positive.numel() * validation_fraction)), positive.numel() - 1)
        if positive.numel() >= 2
        else 0
    )
    negative_validation = min(
        max(1, round(negative.numel() * validation_fraction)), negative.numel() - 1
    )
    validation = torch.cat((positive[:positive_validation], negative[:negative_validation]))
    training = torch.cat((positive[positive_validation:], negative[negative_validation:]))
    return training, validation


def _positive_attack_metrics(
    policy: ActorCritic, observations: Tensor, actions: Tensor
) -> tuple[int, float | None, float | None]:
    positive = actions[:, 3] > 0.5
    count = int(positive.sum().item())
    if count == 0:
        return 0, None, None
    with torch.no_grad():
        outputs = policy.actor(observations[positive]).tanh()[:, 3]
    return count, float(outputs.mean().cpu()), float((outputs > 0.5).float().mean().cpu())


def clone_actor(
    policy: ActorCritic,
    dataset: ExpertDataset,
    *,
    species: Species,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    validation_fraction: float = 0.2,
    positive_attack_weight: float = 100.0,
    predator_attack_log_std: float = -2.0,
    seed: int = 1,
    checkpoint: str | Path | None = None,
) -> ImitationMetrics:
    """Fit ``tanh(actor(local_observation))`` while leaving the critic unchanged."""
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if positive_attack_weight < 1.0:
        raise ValueError("positive_attack_weight must be at least 1")
    if not LOG_STD_MIN <= predator_attack_log_std <= LOG_STD_MAX:
        raise ValueError(f"predator_attack_log_std must be in [{LOG_STD_MIN}, {LOG_STD_MAX}]")
    if len(dataset) < 2:
        raise ValueError(f"at least two {species} expert samples are required")
    if dataset.observations.shape[1] != policy.observation_size:
        raise ValueError("dataset observation size does not match policy")
    if dataset.actions.shape[1] != policy.action_size:
        raise ValueError("dataset action size does not match policy")

    device = next(policy.parameters()).device
    observations = torch.as_tensor(dataset.observations, device=device)
    actions = torch.as_tensor(dataset.actions, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    training_indexes, validation_indexes = _split_indexes(
        actions,
        species=species,
        validation_fraction=validation_fraction,
        generator=generator,
    )
    training_observations = observations[training_indexes]
    training_actions = actions[training_indexes]
    validation_observations = observations[validation_indexes]
    validation_actions = actions[validation_indexes]

    # Behavioral-cloning optimizer state is deliberately not carried into PPO:
    # the actor-only Adam has different moments and often a larger learning rate.
    # A fresh full-policy PPO optimizer is created only when writing the checkpoint.
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=learning_rate, eps=1e-5)
    initial_training_mse = _mse(policy, training_observations, training_actions)
    initial_validation_mse = _mse(policy, validation_observations, validation_actions)
    expert_positive_attacks = (
        int((actions[:, 3] > 0.5).sum().item()) if species == "predator" else 0
    )
    initial_positive = (
        _positive_attack_metrics(policy, validation_observations, validation_actions)
        if species == "predator"
        else (0, None, None)
    )
    epoch_samples = torch.arange(training_indexes.numel(), device=device)
    if species == "predator" and positive_attack_weight > 1.0:
        positive_samples = torch.nonzero(training_actions[:, 3] > 0.5, as_tuple=False).flatten()
        if positive_samples.numel():
            repeats = max(1, round(positive_attack_weight)) - 1
            epoch_samples = torch.cat((epoch_samples, positive_samples.repeat(repeats)))
    for _ in range(epochs):
        order = epoch_samples[
            torch.randperm(epoch_samples.numel(), generator=generator, device=device)
        ]
        for start in range(0, order.numel(), batch_size):
            indexes = order[start : start + batch_size]
            prediction = policy.actor(training_observations[indexes]).tanh()
            target = training_actions[indexes]
            squared_error = (prediction - target).square()
            if species == "predator" and positive_attack_weight > 1.0:
                weights = torch.ones_like(squared_error)
                weights[:, 3] = torch.where(target[:, 3] > 0.5, positive_attack_weight, 1.0)
                loss = (squared_error * weights).sum() / weights.sum()
            else:
                loss = squared_error.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    final_positive = (
        _positive_attack_metrics(policy, validation_observations, validation_actions)
        if species == "predator"
        else (0, None, None)
    )
    if species == "predator":
        # Sparse binary attack decisions need substantially less exploration than
        # continuous steering. Movement dimensions retain their initial variance.
        with torch.no_grad():
            policy.log_std[3] = predator_attack_log_std
    metrics = ImitationMetrics(
        species=species,
        samples=len(dataset),
        training_samples=training_indexes.numel(),
        validation_samples=validation_indexes.numel(),
        initial_training_mse=initial_training_mse,
        final_training_mse=_mse(policy, training_observations, training_actions),
        initial_validation_mse=initial_validation_mse,
        final_validation_mse=_mse(policy, validation_observations, validation_actions),
        expert_positive_attacks=expert_positive_attacks,
        expert_positive_attack_fraction=expert_positive_attacks / len(dataset),
        validation_positive_attacks=final_positive[0],
        initial_positive_attack_output=initial_positive[1],
        final_positive_attack_output=final_positive[1],
        final_positive_attack_recall=final_positive[2],
    )
    if checkpoint is not None:
        trainer = PPOTrainer(policy, PPOConfig())
        trainer.save_checkpoint(
            checkpoint,
            metadata={
                "initialization": "behavioral_cloning",
                "species": species,
                "samples": len(dataset),
                "epochs": epochs,
                "imitation_learning_rate": learning_rate,
                "positive_attack_weight": positive_attack_weight,
                "predator_attack_log_std": predator_attack_log_std,
                "initial_validation_mse": metrics.initial_validation_mse,
                "final_validation_mse": metrics.final_validation_mse,
            },
        )
    return metrics


def make_policy(
    observation_size: int,
    action_size: int,
    *,
    hidden_sizes: tuple[int, ...],
    device: torch.device | str,
) -> ActorCritic:
    """Construct the same feed-forward architecture used by PPO training."""
    return ActorCritic(
        observation_size,
        action_size,
        critic_observation_size=observation_size + CENTRALIZED_FEATURE_SIZE,
        hidden_sizes=hidden_sizes,
    ).to(device)


__all__ = [
    "ExpertDataset",
    "ImitationMetrics",
    "Species",
    "clone_actor",
    "collect_expert_datasets",
    "make_policy",
]
