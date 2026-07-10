from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import numpy as np
import torch

from .baselines import (
    HeuristicPolicyPair,
    LocalHeuristicPolicyPair,
    PrivilegedHeuristicPolicyPair,
    RandomPolicyPair,
)
from .config import CurriculumStage, EnvironmentConfig
from .environment import FishTankEnvironment
from .evaluation import EpisodeMetrics, PolicyFactory, evaluate
from .scenarios import generalization_suite
from .schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from .training.policy import ActorCritic, RecurrentActorCritic, RecurrentState


METRICS = (
    "food_consumed",
    "captures",
    "attack_precision",
    "prey_survival_fraction",
    "predator_survival_fraction",
    "mean_prey_survival_seconds",
    "mean_predator_survival_seconds",
    "mean_prey_energy",
    "mean_predator_energy",
    "prey_energy_spent",
    "predator_energy_spent",
    "prey_energy_spent_per_food",
    "predator_energy_spent_per_capture",
    "prey_predator_detection_transitions",
    "prey_predator_detection_fraction",
    "mean_prey_evasion_progress",
    "prey_escape_alignment_transitions",
    "mean_prey_escape_alignment",
    "predator_prey_tracking_transitions",
    "mean_predator_closing_progress",
    "predator_attack_command_fraction",
    "predator_attack_attempts_per_minute",
    "prey_collapse_seconds",
    "predator_collapse_seconds",
)


@dataclass(frozen=True, slots=True)
class ConfidenceStatistic:
    mean: float
    standard_deviation: float
    ci95_low: float
    ci95_high: float
    samples: int


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    policy: str
    stage: str
    scenario: str
    observation_noise_std: float
    food_distribution: str
    prey: int
    predators: int
    food: int
    seeds: tuple[int, ...]
    statistics: dict[str, ConfidenceStatistic]
    episodes: tuple[EpisodeMetrics, ...]


@dataclass(frozen=True, slots=True)
class PolicyComparison:
    policy: str
    baseline: str
    stage: str
    scenario: str
    paired_statistics: dict[str, ConfidenceStatistic]


@dataclass(frozen=True, slots=True)
class ExperimentReport:
    protocol: int
    confidence_level: float
    results: tuple[ExperimentResult, ...]
    comparisons: tuple[PolicyComparison, ...]


@dataclass(frozen=True, slots=True)
class CheckpointPairSpec:
    """One named prey/predator checkpoint pair included as a matrix policy row."""

    name: str
    prey: Path
    predator: Path | None = None

    def __post_init__(self) -> None:
        if not self.name or self.name in {"random", "heuristic"}:
            raise ValueError("checkpoint name must be non-empty and distinct from baselines")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    policies: tuple[str, ...] = ("random", "heuristic")
    stages: tuple[CurriculumStage, ...] = (
        CurriculumStage.FORAGING,
        CurriculumStage.ECOSYSTEM,
    )
    scenarios: tuple[str, ...] = (
        "default",
        "sparse_resources",
        "dense_resources",
        "low_population",
        "high_population",
        "observation_noise",
        "clustered_food",
        "depth_biased_food",
    )
    seeds: tuple[int, ...] = (101, 102, 103, 104, 105)
    episode_seconds: float = 180.0
    prey_checkpoint: Path | None = None
    predator_checkpoint: Path | None = None
    checkpoints: tuple[CheckpointPairSpec, ...] = ()
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not self.policies or not self.stages or not self.scenarios or not self.seeds:
            raise ValueError("experiment axes and seeds cannot be empty")
        if self.episode_seconds <= 0:
            raise ValueError("episode_seconds must be positive")
        checkpoint_names = {checkpoint.name for checkpoint in self.checkpoints}
        if len(checkpoint_names) != len(self.checkpoints):
            raise ValueError("checkpoint names must be unique")
        allowed = {
            "random",
            "heuristic",
            "local-heuristic",
            "privileged-heuristic",
            *checkpoint_names,
        }
        if self.prey_checkpoint is not None:
            allowed.add("checkpoint")
        invalid = set(self.policies) - allowed
        if invalid:
            raise ValueError(f"unsupported policies: {', '.join(sorted(invalid))}")
        if "checkpoint" in self.policies and self.prey_checkpoint is None:
            raise ValueError("checkpoint experiments require a prey checkpoint")


def confidence_statistic(values: Sequence[float]) -> ConfidenceStatistic:
    """Return a mean, sample standard deviation, and normal 95% confidence interval."""
    if not values:
        raise ValueError("at least one sample is required")
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    deviation = float(array.std(ddof=1)) if array.size > 1 else 0.0
    margin = 1.96 * deviation / math.sqrt(array.size)
    return ConfidenceStatistic(mean, deviation, mean - margin, mean + margin, int(array.size))


Policy = ActorCritic | RecurrentActorCritic


class CheckpointPolicyPair:
    """Deterministic decentralized adapter for feed-forward or GRU PPO checkpoints."""

    def __init__(
        self,
        prey_checkpoint: Path,
        predator_checkpoint: Path | None,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.prey = self._load(prey_checkpoint, PREY_ACTION_SIZE)
        self.predators = (
            self._load(predator_checkpoint, PREDATOR_ACTION_SIZE)
            if predator_checkpoint is not None
            else None
        )
        self.prey_state: RecurrentState | None = None
        self.predator_state: RecurrentState | None = None

    def _load(self, path: Path, expected_actions: int) -> Policy:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        policy_config = dict(payload["policy_config"])
        if int(policy_config["action_size"]) != expected_actions:
            raise ValueError(f"checkpoint {path} has the wrong action size")
        policy_type = policy_config.pop("policy_type", "feed_forward")
        if policy_type in {"feed_forward", "actor_critic"}:
            policy: Policy = ActorCritic(**policy_config).to(self.device)
        elif policy_type == "recurrent_gru":
            policy = RecurrentActorCritic(**policy_config).to(self.device)
        else:
            raise ValueError(f"checkpoint {path} has unsupported policy type {policy_type!r}")
        policy.load_state_dict(payload["policy_state_dict"])
        policy.eval()
        return policy

    def _act(
        self,
        policy: Policy,
        observations: np.ndarray,
        alive: np.ndarray,
        state: RecurrentState | None,
    ) -> tuple[np.ndarray, RecurrentState | None]:
        if observations.shape[-1] != policy.observation_size:
            raise ValueError("checkpoint observation size does not match evaluation environment")
        with torch.no_grad():
            tensor = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
            if isinstance(policy, RecurrentActorCritic):
                if state is None or state.actor.shape[0] != observations.shape[0]:
                    state = policy.initial_state(observations.shape[0], device=self.device)
                alive_tensor = torch.as_tensor(alive, device=self.device, dtype=torch.bool)
                state = state.masked(alive_tensor)
                critic = torch.zeros(
                    (observations.shape[0], policy.critic_observation_size),
                    device=self.device,
                    dtype=torch.float32,
                )
                output = policy.act(tensor, critic, state, deterministic=True)
                actions_tensor = output.actions
                # A dead slot must remain reset even though GRU biases can produce
                # non-zero state from its all-zero observation.
                state = output.state.masked(alive_tensor)
            else:
                actions_tensor = torch.tanh(policy.actor(tensor))
            actions = actions_tensor.cpu().numpy().astype(np.float32)
        actions[~alive] = 0.0
        return actions, state

    def act(self, environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
        prey, self.prey_state = self._act(
            self.prey,
            environment.prey_observations,
            environment.prey_alive,
            self.prey_state,
        )
        if self.predators is None:
            predators = np.zeros(
                (environment.config.population.max_predators, PREDATOR_ACTION_SIZE),
                dtype=np.float32,
            )
        else:
            predators, self.predator_state = self._act(
                self.predators,
                environment.predator_observations,
                environment.predator_alive,
                self.predator_state,
            )
        return prey, predators


def _factory(config: ExperimentConfig, policy: str, stage: CurriculumStage) -> PolicyFactory:
    if policy == "random":
        return lambda environment, seed: RandomPolicyPair.from_config(
            environment, seed=seed + 10_000
        )
    if policy == "heuristic":
        return lambda _environment, _seed: HeuristicPolicyPair()
    if policy == "local-heuristic":
        return lambda _environment, seed: LocalHeuristicPolicyPair.seeded(seed)
    if policy == "privileged-heuristic":
        return lambda _environment, _seed: PrivilegedHeuristicPolicyPair()
    checkpoint = next((item for item in config.checkpoints if item.name == policy), None)
    prey_checkpoint = checkpoint.prey if checkpoint is not None else config.prey_checkpoint
    predator_checkpoint = (
        checkpoint.predator if checkpoint is not None else config.predator_checkpoint
    )
    if stage == CurriculumStage.ECOSYSTEM and predator_checkpoint is None:
        raise ValueError("ecosystem checkpoint experiments require a predator checkpoint")
    assert prey_checkpoint is not None
    return lambda _environment, _seed: CheckpointPolicyPair(
        prey_checkpoint,
        predator_checkpoint,
        device=config.device,
    )


def run_experiment_matrix(
    config: ExperimentConfig,
    *,
    scenario_configs: Mapping[str, EnvironmentConfig] | None = None,
) -> ExperimentReport:
    """Evaluate every policy × stage × scenario cell using matched seeds."""
    available = dict(generalization_suite(seed=config.seeds[0]))
    if scenario_configs is not None:
        available.update(scenario_configs)
    missing = set(config.scenarios) - available.keys()
    if missing:
        raise ValueError(f"unknown scenarios: {', '.join(sorted(missing))}")

    results: list[ExperimentResult] = []
    for policy in config.policies:
        for stage in config.stages:
            factory = _factory(config, policy, stage)
            for scenario in config.scenarios:
                environment = replace(
                    available[scenario],
                    stage=stage,
                    episode_seconds=config.episode_seconds,
                )
                episodes, _ = evaluate(
                    environment,
                    factory,
                    policy_name=policy,
                    seeds=config.seeds,
                )
                statistics = {}
                for metric in METRICS:
                    values = [getattr(episode, metric) for episode in episodes]
                    metric_values = [float(value) for value in values if value is not None]
                    if metric_values:
                        statistics[metric] = confidence_statistic(metric_values)
                population = environment.population
                results.append(
                    ExperimentResult(
                        policy=policy,
                        stage=stage.value,
                        scenario=scenario,
                        observation_noise_std=environment.sensors.observation_noise_std,
                        food_distribution=str(environment.food.spatial_distribution),
                        prey=population.prey,
                        predators=population.predators if environment.predator_enabled else 0,
                        food=population.food,
                        seeds=config.seeds,
                        statistics=statistics,
                        episodes=tuple(episodes),
                    )
                )
    indexed = {(result.policy, result.stage, result.scenario): result for result in results}
    comparisons: list[PolicyComparison] = []
    for result in results:
        baseline = indexed.get(("random", result.stage, result.scenario))
        if result.policy == "random" or baseline is None:
            continue
        if result.seeds != baseline.seeds:
            raise ValueError("paired policy comparisons require identical seed ordering")
        comparisons.append(
            PolicyComparison(
                policy=result.policy,
                baseline="random",
                stage=result.stage,
                scenario=result.scenario,
                paired_statistics=_paired_statistics(result.episodes, baseline.episodes),
            )
        )
    return ExperimentReport(
        protocol=1,
        confidence_level=0.95,
        results=tuple(results),
        comparisons=tuple(comparisons),
    )


def report_json(report: ExperimentReport) -> str:
    return json.dumps(asdict(report), indent=2)


def report_markdown(report: ExperimentReport) -> str:
    lines = [
        "# Fish Tank RL experiment report",
        "",
        "Values are multi-seed means with 95% confidence intervals.",
        "",
        "| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    keys = (
        "food_consumed",
        "captures",
        "prey_survival_fraction",
        "predator_survival_fraction",
        "attack_precision",
    )
    for result in report.results:
        rendered = [_format_statistic(result.statistics[key]) for key in keys]
        lines.append(
            f"| {result.policy} | {result.stage} | {result.scenario} | "
            f"{result.food_distribution} | {result.observation_noise_std:.3f} | "
            f"{' | '.join(rendered)} |"
        )
    lines.extend(
        (
            "",
            "## Behavior diagnostics",
            "",
            "Progress is signed metres per valid same-target transition: positive prey "
            "evasion increases separation and positive predator closing reduces it. Energy "
            "ratios are omitted when no food/capture occurred. Attack commands include outputs "
            "during cooldown; attempts count only cooldown-eligible attacks.",
            "",
            "| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Escape alignment | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    behavior_keys = (
        "prey_energy_spent_per_food",
        "predator_energy_spent_per_capture",
        "mean_prey_evasion_progress",
        "mean_prey_escape_alignment",
        "mean_predator_closing_progress",
        "predator_attack_command_fraction",
        "predator_attack_attempts_per_minute",
        "prey_collapse_seconds",
        "predator_collapse_seconds",
    )
    for result in report.results:
        rendered = [
            _format_statistic(result.statistics[key]) if key in result.statistics else "n/a"
            for key in behavior_keys
        ]
        lines.append(
            f"| {result.policy} | {result.stage} | {result.scenario} | "
            f"{' | '.join(rendered)} |"
        )
    if report.comparisons:
        lines.extend(
            (
                "",
                "## Paired improvements over random",
                "",
                "Each difference uses the same seed. Direction depends on the metric; for "
                "example, higher survival is favorable while lower energy cost is favorable.",
                "",
                "| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |",
                "|---|---|---|---:|---:|---:|---:|",
            )
        )
        for comparison in report.comparisons:
            rendered = [
                _format_statistic(comparison.paired_statistics[key])
                for key in (
                    "food_consumed",
                    "captures",
                    "prey_survival_fraction",
                    "attack_precision",
                )
            ]
            lines.append(
                f"| {comparison.policy} | {comparison.stage} | {comparison.scenario} | "
                f"{' | '.join(rendered)} |"
            )
    return "\n".join(lines) + "\n"


def _format_statistic(statistic: ConfidenceStatistic) -> str:
    margin = (statistic.ci95_high - statistic.ci95_low) / 2
    return f"{statistic.mean:.3f} ± {margin:.3f}"


def _paired_statistics(
    candidates: Sequence[EpisodeMetrics], references: Sequence[EpisodeMetrics]
) -> dict[str, ConfidenceStatistic]:
    statistics: dict[str, ConfidenceStatistic] = {}
    for metric in METRICS:
        differences = []
        for candidate, reference in zip(candidates, references, strict=True):
            candidate_value = getattr(candidate, metric)
            reference_value = getattr(reference, metric)
            if candidate_value is not None and reference_value is not None:
                differences.append(float(candidate_value) - float(reference_value))
        if differences:
            statistics[metric] = confidence_statistic(differences)
    return statistics


def write_report(report: ExperimentReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "experiments.json"
    markdown_path = directory / "experiments.md"
    json_path.write_text(report_json(report) + "\n", encoding="utf-8")
    markdown_path.write_text(report_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def _csv(value: str) -> tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(",") if item.strip())
    if not result:
        raise argparse.ArgumentTypeError("value cannot be empty")
    return result


def _checkpoint_spec(value: str) -> CheckpointPairSpec:
    try:
        name, paths = value.split("=", 1)
        items = paths.split(",", 1)
        prey = Path(items[0])
        predator = Path(items[1]) if len(items) == 2 and items[1] else None
        return CheckpointPairSpec(name.strip(), prey, predator)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "checkpoint must be NAME=PREY_PATH[,PREDATOR_PATH]"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fish Tank RL experiment matrix")
    parser.add_argument("--policies", type=_csv, default=("random", "heuristic"))
    parser.add_argument("--stages", type=_csv, default=("foraging", "ecosystem"))
    parser.add_argument("--scenarios", type=_csv, default=ExperimentConfig().scenarios)
    parser.add_argument("--seeds", type=_csv, default=("101", "102", "103", "104", "105"))
    parser.add_argument("--episode-seconds", type=float, default=180.0)
    parser.add_argument("--prey-checkpoint", type=Path)
    parser.add_argument("--predator-checkpoint", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=_checkpoint_spec,
        action="append",
        default=[],
        help="named comparison pair: NAME=PREY_PATH[,PREDATOR_PATH] (repeatable)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-directory", type=Path, default=Path("reports/latest"))
    arguments = parser.parse_args()
    try:
        config = ExperimentConfig(
            policies=arguments.policies,
            stages=tuple(CurriculumStage(value) for value in arguments.stages),
            scenarios=arguments.scenarios,
            seeds=tuple(int(seed) for seed in arguments.seeds),
            episode_seconds=arguments.episode_seconds,
            prey_checkpoint=arguments.prey_checkpoint,
            predator_checkpoint=arguments.predator_checkpoint,
            checkpoints=tuple(arguments.checkpoint),
            device=arguments.device,
        )
        report = run_experiment_matrix(config)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    json_path, markdown_path = write_report(report, arguments.output_directory)
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path), "cells": len(report.results)}))


if __name__ == "__main__":
    main()
