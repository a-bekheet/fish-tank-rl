from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .config import CurriculumStage, EnvironmentConfig
from .schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from .train import _parse_hidden_sizes
from .training.imitation import (
    ImitationMetrics,
    Species,
    clone_actor,
    collect_expert_datasets,
    make_policy,
)

SpeciesSelection = Literal["prey", "predator", "both"]
ExpertSelection = Literal["local", "privileged"]


@dataclass(frozen=True, slots=True)
class ImitationConfig:
    environment: EnvironmentConfig = EnvironmentConfig()
    sample_steps: int = 1024
    environments: int = 4
    epochs: int = 20
    batch_size: int = 1024
    learning_rate: float = 3e-4
    validation_fraction: float = 0.2
    positive_attack_weight: float = 100.0
    predator_attack_log_std: float = -2.0
    species: SpeciesSelection = "both"
    expert: ExpertSelection = "local"
    hidden_sizes: tuple[int, ...] = (256, 256)
    seed: int = 1
    device: str = "cpu"
    prey_checkpoint: Path | None = Path("checkpoints/prey-imitation.pt")
    predator_checkpoint: Path | None = Path("checkpoints/predator-imitation.pt")

    def __post_init__(self) -> None:
        if min(self.sample_steps, self.environments, self.epochs, self.batch_size) <= 0:
            raise ValueError("sampling and training counts must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning rate must be positive")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation fraction must be in (0, 1)")
        if self.positive_attack_weight < 1.0:
            raise ValueError("positive attack weight must be at least 1")
        if not -5.0 <= self.predator_attack_log_std <= 2.0:
            raise ValueError("predator attack log std must be in [-5, 2]")
        if self.species in ("prey", "both") and self.prey_checkpoint is None:
            raise ValueError("a prey checkpoint path is required")
        if self.species in ("predator", "both") and self.predator_checkpoint is None:
            raise ValueError("a predator checkpoint path is required")
        if self.expert not in ("local", "privileged"):
            raise ValueError("expert must be local or privileged")


def run_imitation(config: ImitationConfig) -> list[ImitationMetrics]:
    """Collect expert trajectories and warm-start selected feed-forward policies."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    datasets = collect_expert_datasets(
        config.environment,
        steps=config.sample_steps,
        environments=config.environments,
        seed=config.seed,
        expert=config.expert,
    )
    selected: tuple[Species, ...] = (
        ("prey", "predator") if config.species == "both" else (config.species,)
    )
    observation_size = datasets["prey"].observations.shape[1]
    results: list[ImitationMetrics] = []
    for offset, species in enumerate(selected):
        action_size = PREY_ACTION_SIZE if species == "prey" else PREDATOR_ACTION_SIZE
        checkpoint = config.prey_checkpoint if species == "prey" else config.predator_checkpoint
        policy = make_policy(
            observation_size,
            action_size,
            hidden_sizes=config.hidden_sizes,
            device=config.device,
        )
        metrics = clone_actor(
            policy,
            datasets[species],
            species=species,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            validation_fraction=config.validation_fraction,
            positive_attack_weight=config.positive_attack_weight,
            predator_attack_log_std=config.predator_attack_log_std,
            seed=config.seed + offset,
            checkpoint=checkpoint,
        )
        results.append(metrics)
        print(json.dumps(asdict(metrics)), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Warm-start shared feed-forward fish policies from heuristic demonstrations"
    )
    parser.add_argument("--species", choices=("prey", "predator", "both"), default="both")
    parser.add_argument(
        "--expert",
        choices=("local", "privileged"),
        default="local",
        help="demonstration controller; local uses only actor-visible observations",
    )
    parser.add_argument(
        "--stage", choices=[stage.value for stage in CurriculumStage], default="ecosystem"
    )
    parser.add_argument("--world-size", type=float, default=100.0)
    parser.add_argument("--episode-seconds", type=float, default=180.0)
    parser.add_argument("--prey", type=int, default=24)
    parser.add_argument("--predators", type=int, default=4)
    parser.add_argument("--food", type=int, default=80)
    parser.add_argument("--sample-steps", type=int, default=1024)
    parser.add_argument("--environments", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--positive-attack-weight",
        type=float,
        default=100.0,
        help="oversampling factor for expert-positive predator attack labels",
    )
    parser.add_argument(
        "--predator-attack-log-std",
        type=float,
        default=-2.0,
        help="initial PPO log standard deviation for the sparse attack action only",
    )
    parser.add_argument("--hidden-sizes", type=_parse_hidden_sizes, default=(256, 256))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--prey-checkpoint", type=Path, default=Path("checkpoints/prey-imitation.pt")
    )
    parser.add_argument(
        "--predator-checkpoint",
        type=Path,
        default=Path("checkpoints/predator-imitation.pt"),
    )
    arguments = parser.parse_args()
    base = EnvironmentConfig()
    population = replace(
        base.population,
        prey=arguments.prey,
        predators=arguments.predators,
        food=arguments.food,
    )
    environment = replace(
        base,
        stage=CurriculumStage(arguments.stage),
        world_size=arguments.world_size,
        episode_seconds=arguments.episode_seconds,
        population=population,
    )
    try:
        config = ImitationConfig(
            environment=environment,
            sample_steps=arguments.sample_steps,
            environments=arguments.environments,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            learning_rate=arguments.learning_rate,
            validation_fraction=arguments.validation_fraction,
            positive_attack_weight=arguments.positive_attack_weight,
            predator_attack_log_std=arguments.predator_attack_log_std,
            species=arguments.species,
            expert=arguments.expert,
            hidden_sizes=arguments.hidden_sizes,
            seed=arguments.seed,
            device=arguments.device,
            prey_checkpoint=arguments.prey_checkpoint,
            predator_checkpoint=arguments.predator_checkpoint,
        )
    except ValueError as error:
        parser.error(str(error))
    run_imitation(config)


if __name__ == "__main__":
    main()
