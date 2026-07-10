from __future__ import annotations

import argparse
import json
import statistics
import time
from copy import deepcopy
from pathlib import Path

import torch

from .environment import FishTankEnvironment
from .schema import PREY_ACTION_SIZE
from .training import (
    CENTRALIZED_FEATURE_SIZE,
    PPOConfig,
    RecurrentActorCritic,
    RecurrentPPOTrainer,
    RecurrentRolloutBatch,
)


class _CapacityScanningTrainer(RecurrentPPOTrainer):
    """Reference implementation of the former all-capacity column scan."""

    def _training_sequence_columns(self, batch: RecurrentRolloutBatch) -> torch.Tensor:
        return torch.arange(batch.valid.shape[1], device=batch.valid.device)


def _synthetic_sparse_batch(
    *, horizon: int, capacity: int, active: int, policy: RecurrentActorCritic
) -> RecurrentRolloutBatch:
    if not 0 < active <= capacity:
        raise ValueError("active sequences must be within capacity")
    generator = torch.Generator().manual_seed(2027)
    observations = torch.randn(
        horizon, capacity, policy.observation_size, generator=generator
    )
    critic_observations = torch.randn(
        horizon, capacity, policy.critic_observation_size, generator=generator
    )
    actions = torch.tanh(
        torch.randn(horizon, capacity, policy.action_size, generator=generator)
    )
    valid = torch.zeros(horizon, capacity, dtype=torch.bool)
    valid[:, :active] = True
    continuation = valid.clone()
    continuation[-1] = False
    scalar = (horizon, capacity)
    advantages = torch.zeros(scalar)
    advantages[:, :active] = torch.randn(horizon, active, generator=generator)
    return RecurrentRolloutBatch(
        observations=observations,
        critic_observations=critic_observations,
        actions=actions,
        old_log_probs=torch.randn(*scalar, generator=generator),
        old_values=torch.randn(*scalar, generator=generator),
        advantages=advantages,
        returns=torch.randn(*scalar, generator=generator),
        valid=valid,
        continuation=continuation,
        initial_actor_state=torch.randn(capacity, policy.hidden_size, generator=generator),
        initial_critic_state=torch.randn(capacity, policy.hidden_size, generator=generator),
    )


def benchmark_recurrent_sparse_update(
    *,
    horizon: int = 128,
    capacity: int = 128,
    active: int = 24,
    hidden_size: int = 128,
    encoder_size: int = 128,
    minibatch_size: int = 1_024,
    repeats: int = 3,
) -> dict[str, float | int]:
    """Compare current PPO with the former capacity-scanning update path."""
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    observation_size = FishTankEnvironment().observation_size
    critic_size = observation_size + CENTRALIZED_FEATURE_SIZE
    torch.manual_seed(2026)
    template = RecurrentActorCritic(
        observation_size,
        PREY_ACTION_SIZE,
        critic_observation_size=critic_size,
        hidden_size=hidden_size,
        encoder_size=encoder_size,
    )
    batch = _synthetic_sparse_batch(
        horizon=horizon, capacity=capacity, active=active, policy=template
    )
    config = PPOConfig(epochs=1, minibatch_size=minibatch_size, target_kl=None)
    optimized_seconds: list[float] = []
    capacity_scan_seconds: list[float] = []
    optimized_updates = capacity_scan_updates = 0
    for repeat in range(repeats):
        # Alternate order to reduce one-sided effects from CPU warm-up.
        trainers = (
            (
                "optimized",
                RecurrentPPOTrainer(deepcopy(template), config),
                optimized_seconds,
            ),
            (
                "capacity_scan",
                _CapacityScanningTrainer(deepcopy(template), config),
                capacity_scan_seconds,
            ),
        )
        if repeat % 2:
            trainers = trainers[::-1]
        for name, trainer, samples in trainers:
            torch.manual_seed(4000 + repeat)
            started = time.perf_counter()
            metrics = trainer.update(batch)
            samples.append(time.perf_counter() - started)
            if name == "optimized":
                optimized_updates = metrics.updates
            else:
                capacity_scan_updates = metrics.updates
    optimized = statistics.median(optimized_seconds)
    capacity_scan = statistics.median(capacity_scan_seconds)
    return {
        "horizon": horizon,
        "capacity_sequences": capacity,
        "active_sequences": active,
        "inactive_sequences": capacity - active,
        "hidden_size": hidden_size,
        "encoder_size": encoder_size,
        "minibatch_size": minibatch_size,
        "repeats": repeats,
        "optimized_updates": optimized_updates,
        "capacity_scan_updates": capacity_scan_updates,
        "optimized_median_seconds": optimized,
        "capacity_scan_median_seconds": capacity_scan,
        "speedup": capacity_scan / optimized,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark sparse recurrent PPO updates")
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--active", type=int, default=24)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--encoder-size", type=int, default=128)
    parser.add_argument("--minibatch-size", type=int, default=1_024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = benchmark_recurrent_sparse_update(
        horizon=arguments.horizon,
        capacity=arguments.capacity,
        active=arguments.active,
        hidden_size=arguments.hidden_size,
        encoder_size=arguments.encoder_size,
        minibatch_size=arguments.minibatch_size,
        repeats=arguments.repeats,
    )
    rendered = json.dumps(result, indent=2)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
