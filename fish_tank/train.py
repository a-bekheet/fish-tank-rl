from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .config import CurriculumStage, EnvironmentConfig
from .schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from .training.collector import CENTRALIZED_FEATURE_SIZE, RolloutCollector
from .training.policy import ActorCritic, RecurrentActorCritic
from .training.ppo import PPOConfig, PPOMetrics, PPOTrainer, RecurrentPPOTrainer
from .vector_env import ProcessVectorEnvironment, SerialVectorEnvironment


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    environment: EnvironmentConfig = EnvironmentConfig()
    updates: int = 100
    environments: int = 8
    horizon: int = 256
    seed: int = 1
    backend: Literal["serial", "process"] = "process"
    device: str = "cpu"
    hidden_sizes: tuple[int, ...] = (256, 256)
    prey_hidden_sizes: tuple[int, ...] | None = None
    predator_hidden_sizes: tuple[int, ...] | None = None
    recurrent: bool = False
    recurrent_hidden_size: int = 128
    recurrent_encoder_size: int = 128
    ppo: PPOConfig = PPOConfig()
    prey_checkpoint: Path | None = None
    predator_checkpoint: Path | None = None
    checkpoint_directory: Path | None = Path("checkpoints")
    checkpoint_interval: int = 10
    train_prey: bool = True
    train_predators: bool = True

    def __post_init__(self) -> None:
        if min(self.updates, self.environments, self.horizon) <= 0:
            raise ValueError("updates, environments, and horizon must be positive")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval cannot be negative")
        if min(self.recurrent_hidden_size, self.recurrent_encoder_size) <= 0:
            raise ValueError("recurrent dimensions must be positive")
        for sizes in (self.hidden_sizes, self.prey_hidden_sizes, self.predator_hidden_sizes):
            if sizes is not None and (not sizes or any(size <= 0 for size in sizes)):
                raise ValueError("hidden sizes must contain positive values")


@dataclass(frozen=True, slots=True)
class UpdateMetrics:
    update: int
    stage: str
    environment_steps: int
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
    prey: PPOMetrics | None
    predator: PPOMetrics | None


def _checkpoint_metadata(
    config: TrainingConfig, *, update: int, environment_steps: int
) -> dict[str, object]:
    """Capture enough context to reproduce the training run, not just load weights."""
    return {
        "stage": config.environment.stage.value,
        "seed": config.seed,
        "update": update,
        "environment_steps": environment_steps,
        "training": {
            "environment": asdict(config.environment),
            "environments": config.environments,
            "horizon": config.horizon,
            "backend": config.backend,
            "device": config.device,
            "recurrent": config.recurrent,
            "hidden_sizes": config.hidden_sizes,
            "prey_hidden_sizes": config.prey_hidden_sizes,
            "predator_hidden_sizes": config.predator_hidden_sizes,
            "recurrent_hidden_size": config.recurrent_hidden_size,
            "recurrent_encoder_size": config.recurrent_encoder_size,
            "ppo": asdict(config.ppo),
            "train_prey": config.train_prey,
            "train_predators": config.train_predators,
            "prey_checkpoint": (
                str(config.prey_checkpoint) if config.prey_checkpoint is not None else None
            ),
            "predator_checkpoint": (
                str(config.predator_checkpoint)
                if config.predator_checkpoint is not None
                else None
            ),
        },
    }


def run_training(config: TrainingConfig) -> list[UpdateMetrics]:
    """Run shared-policy PPO and return one serializable metric record per update."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    environment_configs = [
        replace(config.environment, seed=config.seed + index)
        for index in range(config.environments)
    ]
    vector_type = (
        SerialVectorEnvironment if config.backend == "serial" else ProcessVectorEnvironment
    )
    vector = vector_type(environment_configs)
    try:
        reset = vector.reset(list(range(config.seed, config.seed + config.environments)))
        observation_size = reset.prey_observations.shape[-1]
        critic_size = observation_size + CENTRALIZED_FEATURE_SIZE
        if config.recurrent:
            prey_policy = RecurrentActorCritic(
                observation_size,
                PREY_ACTION_SIZE,
                critic_observation_size=critic_size,
                hidden_size=config.recurrent_hidden_size,
                encoder_size=config.recurrent_encoder_size,
            ).to(device)
            predator_policy = RecurrentActorCritic(
                observation_size,
                PREDATOR_ACTION_SIZE,
                critic_observation_size=critic_size,
                hidden_size=config.recurrent_hidden_size,
                encoder_size=config.recurrent_encoder_size,
            ).to(device)
            prey_trainer = RecurrentPPOTrainer(prey_policy, config.ppo)
            predator_trainer = RecurrentPPOTrainer(predator_policy, config.ppo)
        else:
            prey_policy = ActorCritic(
                observation_size,
                PREY_ACTION_SIZE,
                critic_observation_size=critic_size,
                hidden_sizes=config.prey_hidden_sizes or config.hidden_sizes,
            ).to(device)
            predator_policy = ActorCritic(
                observation_size,
                PREDATOR_ACTION_SIZE,
                critic_observation_size=critic_size,
                hidden_sizes=config.predator_hidden_sizes or config.hidden_sizes,
            ).to(device)
            prey_trainer = PPOTrainer(prey_policy, config.ppo)
            predator_trainer = PPOTrainer(predator_policy, config.ppo)
        if config.prey_checkpoint is not None:
            prey_trainer.load_checkpoint(config.prey_checkpoint, map_location=device)
        if config.predator_checkpoint is not None:
            predator_trainer.load_checkpoint(config.predator_checkpoint, map_location=device)
        # The collector owns reset sequencing. Its first seeds start after the probe reset,
        # ensuring that even initialization episodes have distinct deterministic seeds.
        collector = RolloutCollector(
            vector,
            prey_policy,
            predator_policy,
            horizon=config.horizon,
            seed=config.seed + config.environments,
            device=device,
        )

        history: list[UpdateMetrics] = []
        total_steps = 0
        for update in range(1, config.updates + 1):
            rollouts = collector.collect(
                gamma=config.ppo.gamma,
                gae_lambda=config.ppo.gae_lambda,
            )
            prey_metrics = prey_trainer.update(rollouts.prey) if config.train_prey else None
            predator_metrics = None
            if config.train_predators and bool(rollouts.predators.alive.any()):
                predator_metrics = predator_trainer.update(rollouts.predators)
            total_steps += rollouts.metrics.steps
            record = UpdateMetrics(
                update=update,
                stage=config.environment.stage.value,
                environment_steps=total_steps,
                completed_episodes=rollouts.metrics.completed_episodes,
                food_consumed=rollouts.metrics.food_consumed,
                captures=rollouts.metrics.captures,
                failed_attacks=rollouts.metrics.failed_attacks,
                prey_births=rollouts.metrics.prey_births,
                predator_births=rollouts.metrics.predator_births,
                final_prey_alive=rollouts.metrics.final_prey_alive,
                final_predator_alive=rollouts.metrics.final_predator_alive,
                mean_prey_alive=rollouts.metrics.mean_prey_alive,
                mean_predator_alive=rollouts.metrics.mean_predator_alive,
                mean_prey_reward=rollouts.metrics.mean_prey_reward,
                mean_predator_reward=rollouts.metrics.mean_predator_reward,
                prey=prey_metrics,
                predator=predator_metrics,
            )
            history.append(record)
            print(json.dumps(asdict(record)), flush=True)

            if config.checkpoint_directory is not None and (
                update == config.updates
                or (config.checkpoint_interval > 0 and update % config.checkpoint_interval == 0)
            ):
                metadata = _checkpoint_metadata(
                    config, update=update, environment_steps=total_steps
                )
                prey_trainer.save_checkpoint(
                    config.checkpoint_directory / f"prey-update-{update:06d}.pt",
                    metadata=metadata,
                )
                if predator_metrics is not None:
                    predator_trainer.save_checkpoint(
                        config.checkpoint_directory / f"predator-update-{update:06d}.pt",
                        metadata=metadata,
                    )
        return history
    finally:
        vector.close()


def _parse_hidden_sizes(value: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("hidden sizes must be comma-separated integers") from error
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("hidden sizes must be positive")
    return sizes


def main() -> None:
    base_environment = EnvironmentConfig()
    parser = argparse.ArgumentParser(description="Train shared prey and predator PPO policies")
    parser.add_argument(
        "--stage", choices=[stage.value for stage in CurriculumStage], default="foraging"
    )
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--environments", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--backend", choices=("serial", "process"), default="process")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-sizes", type=_parse_hidden_sizes, default=(256, 256))
    parser.add_argument(
        "--prey-hidden-sizes",
        type=_parse_hidden_sizes,
        help="override feed-forward architecture for the prey policy",
    )
    parser.add_argument(
        "--predator-hidden-sizes",
        type=_parse_hidden_sizes,
        help="override feed-forward architecture for the predator policy",
    )
    parser.add_argument("--recurrent", action="store_true", help="train GRU shared policies")
    parser.add_argument("--recurrent-hidden-size", type=int, default=128)
    parser.add_argument("--recurrent-encoder-size", type=int, default=128)
    parser.add_argument("--episode-seconds", type=float, default=180.0)
    parser.add_argument("--world-size", type=float, default=100.0)
    parser.add_argument("--prey", type=int, default=24)
    parser.add_argument("--predators", type=int, default=4)
    parser.add_argument("--food", type=int, default=80)
    parser.add_argument(
        "--observation-noise-std",
        type=float,
        default=base_environment.sensors.observation_noise_std,
        help="Gaussian noise applied only to continuous visible observation features",
    )
    parser.add_argument(
        "--ecology",
        action="store_true",
        help="enable continuous food spawning and population reproduction",
    )
    parser.add_argument(
        "--food-spawn-rate",
        type=float,
        default=base_environment.ecology.food_spawn_rate_per_second,
        help="ecology food particles spawned per second",
    )
    parser.add_argument(
        "--prey-meal-threshold",
        type=int,
        default=base_environment.ecology.prey_meals_per_offspring,
        help="meals a prey must consume before it can reproduce",
    )
    parser.add_argument(
        "--predator-capture-threshold",
        type=int,
        default=base_environment.ecology.predator_captures_per_offspring,
        help="captures a predator must make before it can reproduce",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument(
        "--prey-checkpoint",
        type=Path,
        help="resume a prey policy (for example, to continue foraging training in ecosystem mode)",
    )
    parser.add_argument("--predator-checkpoint", type=Path, help="resume a predator policy")
    parser.add_argument("--checkpoint-directory", type=Path, default=Path("checkpoints"))
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--freeze-prey", action="store_true")
    parser.add_argument("--freeze-predators", action="store_true")
    arguments = parser.parse_args()
    environment = replace(
        base_environment,
        stage=CurriculumStage(arguments.stage),
        episode_seconds=arguments.episode_seconds,
        world_size=arguments.world_size,
        population=replace(
            base_environment.population,
            prey=arguments.prey,
            predators=arguments.predators,
            food=arguments.food,
        ),
        sensors=replace(
            base_environment.sensors,
            observation_noise_std=arguments.observation_noise_std,
        ),
        ecology=replace(
            base_environment.ecology,
            enabled=arguments.ecology,
            food_spawn_rate_per_second=arguments.food_spawn_rate,
            prey_meals_per_offspring=arguments.prey_meal_threshold,
            predator_captures_per_offspring=arguments.predator_capture_threshold,
        ),
    )
    try:
        configuration = TrainingConfig(
            environment=environment,
            updates=arguments.updates,
            environments=arguments.environments,
            horizon=arguments.horizon,
            seed=arguments.seed,
            backend=arguments.backend,
            device=arguments.device,
            hidden_sizes=arguments.hidden_sizes,
            prey_hidden_sizes=arguments.prey_hidden_sizes,
            predator_hidden_sizes=arguments.predator_hidden_sizes,
            recurrent=arguments.recurrent,
            recurrent_hidden_size=arguments.recurrent_hidden_size,
            recurrent_encoder_size=arguments.recurrent_encoder_size,
            ppo=PPOConfig(
                learning_rate=arguments.learning_rate,
                epochs=arguments.epochs,
                minibatch_size=arguments.minibatch_size,
            ),
            prey_checkpoint=arguments.prey_checkpoint,
            predator_checkpoint=arguments.predator_checkpoint,
            checkpoint_directory=arguments.checkpoint_directory,
            checkpoint_interval=arguments.checkpoint_interval,
            train_prey=not arguments.freeze_prey,
            train_predators=not arguments.freeze_predators,
        )
    except ValueError as error:
        parser.error(str(error))
    run_training(configuration)


if __name__ == "__main__":
    main()
