from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .baselines import HeuristicPolicyPair, RandomPolicyPair
from .checkpoint_policy import InspectableCheckpointPolicyPair
from .config import CurriculumStage, EnvironmentConfig
from .environment import FishTankEnvironment
from .replay import TrajectoryRecorder


def record_episode(
    output: str | Path,
    *,
    config: EnvironmentConfig,
    seed: int,
    policy_name: str = "heuristic",
    prey_checkpoint: str | Path | None = None,
    predator_checkpoint: str | Path | None = None,
    device: str = "cpu",
) -> Path:
    environment = FishTankEnvironment(config)
    if policy_name == "heuristic":
        policy = HeuristicPolicyPair()
        recorded_policy_name = policy_name
    elif policy_name == "random":
        policy = RandomPolicyPair.from_config(config, seed=seed + 10_000)
        recorded_policy_name = policy_name
    elif policy_name == "checkpoint":
        if prey_checkpoint is None:
            raise ValueError("checkpoint recording requires a prey checkpoint")
        policy = InspectableCheckpointPolicyPair(
            prey_checkpoint,
            predator_checkpoint,
            device=device,
        )
        recorded_policy_name = policy.label
    else:
        raise ValueError(f"unknown recording policy: {policy_name}")
    recorder = TrajectoryRecorder(
        environment, seed=seed, policy_name=recorded_policy_name
    )
    while True:
        result = recorder.step(*policy.act(environment))
        mask_dead = getattr(policy, "mask_dead", None)
        if callable(mask_dead):
            mask_dead(environment)
        if result.terminated or result.truncated:
            break
    return recorder.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a deterministic baseline trajectory")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--policy", choices=("random", "heuristic", "checkpoint"), default="heuristic"
    )
    parser.add_argument("--prey-checkpoint", type=Path)
    parser.add_argument("--predator-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage", choices=[stage.value for stage in CurriculumStage], default="ecosystem")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episode-seconds", type=float, default=30.0)
    arguments = parser.parse_args()
    if arguments.policy == "checkpoint" and arguments.prey_checkpoint is None:
        parser.error("--policy checkpoint requires --prey-checkpoint")
    if arguments.policy != "checkpoint" and (
        arguments.prey_checkpoint is not None or arguments.predator_checkpoint is not None
    ):
        parser.error("checkpoint paths require --policy checkpoint")
    config = replace(
        EnvironmentConfig(),
        stage=CurriculumStage(arguments.stage),
        seed=arguments.seed,
        episode_seconds=arguments.episode_seconds,
    )
    destination = record_episode(
        arguments.output,
        config=config,
        seed=arguments.seed,
        policy_name=arguments.policy,
        prey_checkpoint=arguments.prey_checkpoint,
        predator_checkpoint=arguments.predator_checkpoint,
        device=arguments.device,
    )
    print(
        json.dumps(
            {
                "replay": str(destination),
                "policy": arguments.policy,
                "stage": arguments.stage,
                "seed": arguments.seed,
            }
        )
    )


if __name__ == "__main__":
    main()
