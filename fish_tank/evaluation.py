from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from .baselines import (
    HeuristicPolicyPair,
    HeuristicPredatorPolicy,
    HeuristicPreyPolicy,
    LocalHeuristicPolicyPair,
    LocalHeuristicPredatorPolicy,
    LocalHeuristicPreyPolicy,
    PrivilegedHeuristicPolicyPair,
    PrivilegedHeuristicPredatorPolicy,
    PrivilegedHeuristicPreyPolicy,
    RandomPolicy,
    RandomPolicyPair,
)
from .config import CurriculumStage, EcologyConfig, EnvironmentConfig
from .environment import FishTankEnvironment
from .schema import PREDATOR_ACTION_SIZE
from .training.policy import ActorCritic


class PolicyPair(Protocol):
    def act(self, environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]: ...


PolicyFactory = Callable[[EnvironmentConfig, int], PolicyPair]


@dataclass(frozen=True, slots=True)
class PopulationSnapshot:
    """One point in an episode population curve."""

    elapsed_seconds: float
    food: int
    prey: int
    predators: int


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    policy: str
    stage: str
    seed: int
    steps: int
    elapsed_seconds: float
    food_consumed: int
    captures: int
    failed_attacks: int
    prey_births: int
    predator_births: int
    attack_precision: float
    prey_survival_fraction: float
    predator_survival_fraction: float
    mean_prey_survival_seconds: float
    mean_predator_survival_seconds: float
    mean_prey_energy: float
    mean_predator_energy: float
    peak_food_population: int
    peak_prey_population: int
    peak_predator_population: int
    final_food_population: int
    final_prey_population: int
    final_predator_population: int
    terminated: bool
    truncated: bool
    # Evaluator-derived behavior metrics. Optional ratios/progress values are
    # null when the episode supplies no valid denominator (for example, no
    # captures); zero would incorrectly imply perfect efficiency.
    prey_energy_spent: float = 0.0
    predator_energy_spent: float = 0.0
    prey_energy_spent_per_food: float | None = None
    predator_energy_spent_per_capture: float | None = None
    prey_predator_detection_transitions: int = 0
    prey_predator_detection_fraction: float = 0.0
    mean_prey_evasion_progress: float | None = None
    prey_escape_alignment_transitions: int = 0
    mean_prey_escape_alignment: float | None = None
    predator_prey_tracking_transitions: int = 0
    mean_predator_closing_progress: float | None = None
    predator_attack_command_fraction: float = 0.0
    predator_attack_attempts_per_minute: float = 0.0
    prey_collapse_seconds: float | None = None
    predator_collapse_seconds: float | None = None
    population_curve: tuple[PopulationSnapshot, ...] = ()


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    policy: str
    episodes: int
    mean_food_consumed: float
    mean_captures: float
    mean_attack_precision: float
    mean_prey_births: float
    mean_predator_births: float
    mean_prey_survival_fraction: float
    mean_predator_survival_fraction: float
    mean_prey_survival_seconds: float
    mean_predator_survival_seconds: float
    mean_peak_food_population: float
    mean_peak_prey_population: float
    mean_peak_predator_population: float
    mean_final_food_population: float
    mean_final_prey_population: float
    mean_final_predator_population: float
    mean_prey_energy_spent: float = 0.0
    mean_predator_energy_spent: float = 0.0
    mean_prey_energy_spent_per_food: float | None = None
    mean_predator_energy_spent_per_capture: float | None = None
    mean_prey_predator_detection_transitions: float = 0.0
    mean_prey_predator_detection_fraction: float = 0.0
    mean_prey_evasion_progress: float | None = None
    mean_prey_escape_alignment_transitions: float = 0.0
    mean_prey_escape_alignment: float | None = None
    mean_predator_prey_tracking_transitions: float = 0.0
    mean_predator_closing_progress: float | None = None
    mean_predator_attack_command_fraction: float = 0.0
    mean_predator_attack_attempts_per_minute: float = 0.0
    mean_prey_collapse_seconds: float | None = None
    mean_predator_collapse_seconds: float | None = None


class _BehaviorTracker:
    """Accumulate policy behavior from public simulation state, not rewards."""

    def __init__(self, environment: FishTankEnvironment) -> None:
        self.environment = environment
        self.prey_energy_spent = 0.0
        self.predator_energy_spent = 0.0
        self.prey_evasion_progress = 0.0
        self.prey_detection_transitions = 0
        self.prey_alive_steps = 0
        self.prey_escape_alignment = 0.0
        self.prey_escape_alignment_transitions = 0
        self.predator_closing_progress = 0.0
        self.predator_tracking_transitions = 0
        self.predator_attack_commands = 0
        self.predator_alive_steps = 0
        self.predator_alive_seconds = 0.0
        self.prey_collapse_seconds: float | None = (
            None if np.any(environment.prey_alive) else 0.0
        )
        self.predator_collapse_seconds: float | None = (
            0.0
            if environment.config.predator_enabled and not np.any(environment.predator_alive)
            else None
        )
        self.population_curve = [self._population_snapshot()]

    def before_step(
        self, prey_actions: np.ndarray, predator_actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
        environment = self.environment
        prey_targets, prey_distances = _nearest_visible_targets(
            environment.prey_position,
            environment.prey_yaw_pitch,
            environment.prey_alive,
            environment.predator_position,
            environment.predator_alive,
            environment.config.sensors.prey_vision_distance,
            environment,
        )
        predator_targets, predator_distances = _nearest_visible_targets(
            environment.predator_position,
            environment.predator_yaw_pitch,
            environment.predator_alive,
            environment.prey_position,
            environment.prey_alive,
            environment.config.sensors.predator_vision_distance,
            environment,
        )
        alive_predators = environment.predator_alive
        self.prey_alive_steps += int(np.count_nonzero(environment.prey_alive))
        clipped_attack = np.clip(predator_actions[:, 3], -1.0, 1.0)
        self.predator_attack_commands += int(
            np.count_nonzero(alive_predators & (clipped_attack > environment.config.fish.attack_threshold))
        )
        alive_count = int(np.count_nonzero(alive_predators))
        self.predator_alive_steps += alive_count
        self.predator_alive_seconds += alive_count * environment.config.delta_time
        attempts = environment.captures + environment.failed_attacks
        return (
            prey_targets,
            prey_distances,
            predator_targets,
            predator_distances,
            attempts,
            environment.prey_alive.copy(),
            environment.predator_alive.copy(),
        )

    def after_step(
        self,
        before: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            int,
            np.ndarray,
            np.ndarray,
        ],
        prey_actions: np.ndarray,
        predator_actions: np.ndarray,
    ) -> None:
        environment = self.environment
        (
            prey_targets,
            prey_distances,
            predator_targets,
            predator_distances,
            attempts,
            prey_alive_before,
            predator_alive_before,
        ) = before
        self._accumulate_progress(
            environment.prey_position,
            environment.prey_velocity,
            environment.prey_alive,
            environment.predator_position,
            environment.predator_alive,
            prey_targets,
            prey_distances,
            evasion=True,
        )
        self._accumulate_progress(
            environment.predator_position,
            environment.predator_velocity,
            environment.predator_alive,
            environment.prey_position,
            environment.prey_alive,
            predator_targets,
            predator_distances,
            evasion=False,
        )
        new_attempts = environment.captures + environment.failed_attacks - attempts
        self.prey_energy_spent += _movement_energy_charge(
            prey_alive_before,
            environment.prey_alive,
            environment.prey_energy,
            environment.prey_velocity,
            prey_actions,
            environment.config.movement.prey_max_speed,
            environment,
        )
        self.predator_energy_spent += _movement_energy_charge(
            predator_alive_before,
            environment.predator_alive,
            environment.predator_energy,
            environment.predator_velocity,
            predator_actions,
            environment.config.movement.predator_max_speed,
            environment,
        ) + new_attempts * environment.config.energy.attack_cost

        elapsed = environment.step_count * environment.config.delta_time
        if self.prey_collapse_seconds is None and not np.any(environment.prey_alive):
            self.prey_collapse_seconds = elapsed
        if (
            environment.config.predator_enabled
            and self.predator_collapse_seconds is None
            and not np.any(environment.predator_alive)
        ):
            self.predator_collapse_seconds = elapsed
        if environment.step_count % environment.config.physics_hz == 0:
            self.population_curve.append(self._population_snapshot())

    def finish(self) -> None:
        snapshot = self._population_snapshot()
        if self.population_curve[-1].elapsed_seconds != snapshot.elapsed_seconds:
            self.population_curve.append(snapshot)

    def _accumulate_progress(
        self,
        observer_position: np.ndarray,
        observer_velocity: np.ndarray,
        observer_alive: np.ndarray,
        target_position: np.ndarray,
        target_alive: np.ndarray,
        target_indexes: np.ndarray,
        previous_distance: np.ndarray,
        *,
        evasion: bool,
    ) -> None:
        observers = np.flatnonzero(target_indexes >= 0)
        if observers.size == 0:
            return
        targets = target_indexes[observers]
        valid = observer_alive[observers] & target_alive[targets]
        observers = observers[valid]
        targets = targets[valid]
        if observers.size == 0:
            return
        current = np.linalg.norm(target_position[targets] - observer_position[observers], axis=1)
        delta = current - previous_distance[observers]
        if evasion:
            self.prey_evasion_progress += float(np.sum(delta))
            self.prey_detection_transitions += int(delta.size)
            away = observer_position[observers] - target_position[targets]
            away_norm = np.linalg.norm(away, axis=1)
            speed = np.linalg.norm(observer_velocity[observers], axis=1)
            moving = (away_norm > 1e-8) & (speed > 1e-8)
            if np.any(moving):
                alignment = np.einsum(
                    "ij,ij->i",
                    observer_velocity[observers][moving] / speed[moving, None],
                    away[moving] / away_norm[moving, None],
                )
                self.prey_escape_alignment += float(np.sum(alignment))
                self.prey_escape_alignment_transitions += int(alignment.size)
        else:
            self.predator_closing_progress += float(np.sum(-delta))
            self.predator_tracking_transitions += int(delta.size)

    def _population_snapshot(self) -> PopulationSnapshot:
        environment = self.environment
        return PopulationSnapshot(
            elapsed_seconds=environment.step_count * environment.config.delta_time,
            food=int(np.count_nonzero(environment.food_active)),
            prey=int(np.count_nonzero(environment.prey_alive)),
            predators=int(np.count_nonzero(environment.predator_alive)),
        )


def _nearest_visible_targets(
    observer_position: np.ndarray,
    observer_yaw_pitch: np.ndarray,
    observer_alive: np.ndarray,
    target_position: np.ndarray,
    target_alive: np.ndarray,
    vision_distance: float,
    environment: FishTankEnvironment,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the identity/distance of each observer's nearest detectable target."""
    targets = np.full(observer_alive.shape[0], -1, dtype=np.intp)
    distances = np.zeros(observer_alive.shape[0], dtype=np.float32)
    observers = np.flatnonzero(observer_alive)
    candidates = np.flatnonzero(target_alive)
    if observers.size == 0 or candidates.size == 0:
        return targets, distances
    relative = target_position[candidates][None, :, :] - observer_position[observers, None, :]
    distance = np.linalg.norm(relative, axis=2)
    forward = environment._forward(observer_yaw_pitch[observers])
    _, right, up = zip(
        *(environment._basis(observer_yaw_pitch[index]) for index in observers), strict=True
    )
    right_array = np.asarray(right)
    up_array = np.asarray(up)
    local_forward = np.einsum("ocj,oj->oc", relative, forward)
    local_right = np.einsum("ocj,oj->oc", relative, right_array)
    local_up = np.einsum("ocj,oj->oc", relative, up_array)
    bearing = np.arctan2(local_right, local_forward)
    elevation = np.arctan2(local_up, np.sqrt(local_right**2 + local_forward**2))
    sensors = environment.config.sensors
    visible = (distance <= sensors.proximity_radius) | (
        (distance <= vision_distance)
        & (local_forward > 0)
        & (np.abs(bearing) <= np.deg2rad(sensors.horizontal_fov_degrees / 2))
        & (np.abs(elevation) <= np.deg2rad(sensors.vertical_fov_degrees / 2))
    )
    masked = np.where(visible, distance, np.inf)
    nearest = np.argmin(masked, axis=1)
    rows = np.arange(observers.size)
    found = np.isfinite(masked[rows, nearest])
    found_observers = observers[found]
    targets[found_observers] = candidates[nearest[found]]
    distances[found_observers] = masked[rows[found], nearest[found]].astype(np.float32)
    return targets, distances


def _movement_energy_charge(
    alive_before: np.ndarray,
    alive_after: np.ndarray,
    energy_after: np.ndarray,
    velocity_after: np.ndarray,
    actions: np.ndarray,
    max_speed: float,
    environment: FishTankEnvironment,
) -> float:
    """Reconstruct the exact metabolic/movement charge applied by one step.

    Captured prey keep positive energy and are removed before energy drain, while
    starved fish are clamped to zero. That lets the evaluator distinguish both
    outcomes without reading rewards or changing the environment.
    """
    charged = alive_before & (alive_after | (energy_after <= 0))
    indexes = np.flatnonzero(charged)
    if indexes.size == 0:
        return 0.0
    speed_squared = np.einsum(
        "ij,ij->i", velocity_after[indexes], velocity_after[indexes]
    ) / max_speed**2
    thrust_squared = np.square(np.clip(actions[indexes, 0], -1.0, 1.0))
    config = environment.config.energy
    return float(
        environment.config.delta_time
        * np.sum(
            config.baseline_cost
            + config.velocity_squared_cost * speed_squared
            + config.acceleration_squared_cost * thrust_squared
        )
    )


def run_episode(
    config: EnvironmentConfig,
    policy: PolicyPair,
    *,
    seed: int,
    policy_name: str,
) -> EpisodeMetrics:
    environment = FishTankEnvironment(config)
    environment.reset(seed=seed)
    prey_lifetime = np.zeros(config.population.max_prey, dtype=np.float32)
    predator_lifetime = np.zeros(config.population.max_predators, dtype=np.float32)
    prey_ever_alive = environment.prey_alive.copy()
    predator_ever_alive = environment.predator_alive.copy()
    peak_food = int(np.count_nonzero(environment.food_active))
    peak_prey = int(np.count_nonzero(environment.prey_alive))
    peak_predators = int(np.count_nonzero(environment.predator_alive))
    behavior = _BehaviorTracker(environment)
    result = None
    while True:
        prey_lifetime[environment.prey_alive] += config.delta_time
        predator_lifetime[environment.predator_alive] += config.delta_time
        prey_actions, predator_actions = policy.act(environment)
        before = behavior.before_step(prey_actions, predator_actions)
        result = environment.step(prey_actions, predator_actions)
        behavior.after_step(before, prey_actions, predator_actions)
        prey_ever_alive |= environment.prey_alive
        predator_ever_alive |= environment.predator_alive
        peak_food = max(peak_food, int(np.count_nonzero(environment.food_active)))
        peak_prey = max(peak_prey, int(np.count_nonzero(environment.prey_alive)))
        peak_predators = max(
            peak_predators, int(np.count_nonzero(environment.predator_alive))
        )
        if result.terminated or result.truncated:
            break
    behavior.finish()

    total_prey = max(config.population.prey + environment.prey_births, 1)
    initial_predators = config.population.predators if config.predator_enabled else 0
    total_predators = initial_predators + environment.predator_births
    attack_count = environment.captures + environment.failed_attacks
    return EpisodeMetrics(
        policy=policy_name,
        stage=config.stage.value,
        seed=seed,
        steps=environment.step_count,
        elapsed_seconds=environment.step_count * config.delta_time,
        food_consumed=environment.food_consumed,
        captures=environment.captures,
        failed_attacks=environment.failed_attacks,
        prey_births=environment.prey_births,
        predator_births=environment.predator_births,
        attack_precision=environment.captures / attack_count if attack_count else 0.0,
        prey_survival_fraction=float(np.count_nonzero(environment.prey_alive) / total_prey),
        predator_survival_fraction=(
            float(np.count_nonzero(environment.predator_alive) / total_predators)
            if total_predators
            else 1.0
        ),
        mean_prey_survival_seconds=_ever_alive_mean(prey_lifetime, prey_ever_alive),
        mean_predator_survival_seconds=(
            _ever_alive_mean(predator_lifetime, predator_ever_alive)
            if total_predators
            else 0.0
        ),
        mean_prey_energy=_alive_mean(environment.prey_energy, environment.prey_alive),
        mean_predator_energy=_alive_mean(environment.predator_energy, environment.predator_alive),
        peak_food_population=peak_food,
        peak_prey_population=peak_prey,
        peak_predator_population=peak_predators,
        final_food_population=int(np.count_nonzero(environment.food_active)),
        final_prey_population=int(np.count_nonzero(environment.prey_alive)),
        final_predator_population=int(np.count_nonzero(environment.predator_alive)),
        terminated=result.terminated,
        truncated=result.truncated,
        prey_energy_spent=behavior.prey_energy_spent,
        predator_energy_spent=behavior.predator_energy_spent,
        prey_energy_spent_per_food=(
            behavior.prey_energy_spent / environment.food_consumed
            if environment.food_consumed
            else None
        ),
        predator_energy_spent_per_capture=(
            behavior.predator_energy_spent / environment.captures
            if environment.captures
            else None
        ),
        prey_predator_detection_transitions=behavior.prey_detection_transitions,
        prey_predator_detection_fraction=(
            behavior.prey_detection_transitions / behavior.prey_alive_steps
            if behavior.prey_alive_steps
            else 0.0
        ),
        mean_prey_evasion_progress=(
            behavior.prey_evasion_progress / behavior.prey_detection_transitions
            if behavior.prey_detection_transitions
            else None
        ),
        prey_escape_alignment_transitions=behavior.prey_escape_alignment_transitions,
        mean_prey_escape_alignment=(
            behavior.prey_escape_alignment / behavior.prey_escape_alignment_transitions
            if behavior.prey_escape_alignment_transitions
            else None
        ),
        predator_prey_tracking_transitions=behavior.predator_tracking_transitions,
        mean_predator_closing_progress=(
            behavior.predator_closing_progress / behavior.predator_tracking_transitions
            if behavior.predator_tracking_transitions
            else None
        ),
        predator_attack_command_fraction=(
            behavior.predator_attack_commands / behavior.predator_alive_steps
            if behavior.predator_alive_steps
            else 0.0
        ),
        predator_attack_attempts_per_minute=(
            60.0 * attack_count / behavior.predator_alive_seconds
            if behavior.predator_alive_seconds
            else 0.0
        ),
        prey_collapse_seconds=behavior.prey_collapse_seconds,
        predator_collapse_seconds=behavior.predator_collapse_seconds,
        population_curve=tuple(behavior.population_curve),
    )


def evaluate(
    config: EnvironmentConfig,
    factory: PolicyFactory,
    *,
    policy_name: str,
    seeds: Sequence[int],
) -> tuple[list[EpisodeMetrics], EvaluationSummary]:
    episodes = [
        run_episode(
            config,
            factory(config, seed),
            seed=seed,
            policy_name=policy_name,
        )
        for seed in seeds
    ]
    summary = EvaluationSummary(
        policy=policy_name,
        episodes=len(episodes),
        mean_food_consumed=float(np.mean([episode.food_consumed for episode in episodes])),
        mean_captures=float(np.mean([episode.captures for episode in episodes])),
        mean_attack_precision=float(np.mean([episode.attack_precision for episode in episodes])),
        mean_prey_births=float(np.mean([episode.prey_births for episode in episodes])),
        mean_predator_births=float(np.mean([episode.predator_births for episode in episodes])),
        mean_prey_survival_fraction=float(
            np.mean([episode.prey_survival_fraction for episode in episodes])
        ),
        mean_predator_survival_fraction=float(
            np.mean([episode.predator_survival_fraction for episode in episodes])
        ),
        mean_prey_survival_seconds=float(
            np.mean([episode.mean_prey_survival_seconds for episode in episodes])
        ),
        mean_predator_survival_seconds=float(
            np.mean([episode.mean_predator_survival_seconds for episode in episodes])
        ),
        mean_peak_food_population=float(
            np.mean([episode.peak_food_population for episode in episodes])
        ),
        mean_peak_prey_population=float(
            np.mean([episode.peak_prey_population for episode in episodes])
        ),
        mean_peak_predator_population=float(
            np.mean([episode.peak_predator_population for episode in episodes])
        ),
        mean_final_food_population=float(
            np.mean([episode.final_food_population for episode in episodes])
        ),
        mean_final_prey_population=float(
            np.mean([episode.final_prey_population for episode in episodes])
        ),
        mean_final_predator_population=float(
            np.mean([episode.final_predator_population for episode in episodes])
        ),
        mean_prey_energy_spent=float(
            np.mean([episode.prey_energy_spent for episode in episodes])
        ),
        mean_predator_energy_spent=float(
            np.mean([episode.predator_energy_spent for episode in episodes])
        ),
        mean_prey_energy_spent_per_food=_optional_mean(
            [episode.prey_energy_spent_per_food for episode in episodes]
        ),
        mean_predator_energy_spent_per_capture=_optional_mean(
            [episode.predator_energy_spent_per_capture for episode in episodes]
        ),
        mean_prey_predator_detection_transitions=float(
            np.mean([episode.prey_predator_detection_transitions for episode in episodes])
        ),
        mean_prey_predator_detection_fraction=float(
            np.mean([episode.prey_predator_detection_fraction for episode in episodes])
        ),
        mean_prey_evasion_progress=_optional_mean(
            [episode.mean_prey_evasion_progress for episode in episodes]
        ),
        mean_prey_escape_alignment_transitions=float(
            np.mean([episode.prey_escape_alignment_transitions for episode in episodes])
        ),
        mean_prey_escape_alignment=_optional_mean(
            [episode.mean_prey_escape_alignment for episode in episodes]
        ),
        mean_predator_prey_tracking_transitions=float(
            np.mean([episode.predator_prey_tracking_transitions for episode in episodes])
        ),
        mean_predator_closing_progress=_optional_mean(
            [episode.mean_predator_closing_progress for episode in episodes]
        ),
        mean_predator_attack_command_fraction=float(
            np.mean([episode.predator_attack_command_fraction for episode in episodes])
        ),
        mean_predator_attack_attempts_per_minute=float(
            np.mean([episode.predator_attack_attempts_per_minute for episode in episodes])
        ),
        mean_prey_collapse_seconds=_optional_mean(
            [episode.prey_collapse_seconds for episode in episodes]
        ),
        mean_predator_collapse_seconds=_optional_mean(
            [episode.predator_collapse_seconds for episode in episodes]
        ),
    )
    return episodes, summary


def _alive_mean(values: np.ndarray, alive: np.ndarray) -> float:
    return float(np.mean(values[alive])) if np.any(alive) else 0.0


def _ever_alive_mean(values: np.ndarray, ever_alive: np.ndarray) -> float:
    return float(np.mean(values[ever_alive])) if np.any(ever_alive) else 0.0


def _optional_mean(values: Sequence[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return float(np.mean(available)) if available else None


def random_factory(config: EnvironmentConfig, seed: int) -> RandomPolicyPair:
    return RandomPolicyPair.from_config(config, seed=seed + 10_000)


def heuristic_factory(_: EnvironmentConfig, __: int) -> HeuristicPolicyPair:
    """Legacy alias for the historical privileged heuristic."""
    return HeuristicPolicyPair()


def local_heuristic_factory(_: EnvironmentConfig, seed: int) -> LocalHeuristicPolicyPair:
    return LocalHeuristicPolicyPair.seeded(seed)


def privileged_heuristic_factory(
    _: EnvironmentConfig, __: int
) -> PrivilegedHeuristicPolicyPair:
    return PrivilegedHeuristicPolicyPair()


class PredatorEvaluationPair:
    """Hold prey heuristic behavior fixed while evaluating one predator controller."""

    def __init__(
        self,
        config: EnvironmentConfig,
        *,
        predator: str,
        seed: int,
        checkpoint: Path | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.prey: LocalHeuristicPreyPolicy | PrivilegedHeuristicPreyPolicy
        self.prey = LocalHeuristicPreyPolicy()
        self.predator_kind = predator
        self.predator: (
            LocalHeuristicPredatorPolicy
            | PrivilegedHeuristicPredatorPolicy
            | RandomPolicy
            | ActorCritic
        )
        self.device = torch.device(device)
        if predator == "heuristic":
            self.predator = HeuristicPredatorPolicy()
            self.prey = HeuristicPreyPolicy()
        elif predator == "local-heuristic":
            self.predator = LocalHeuristicPredatorPolicy()
        elif predator == "privileged-heuristic":
            self.predator = PrivilegedHeuristicPredatorPolicy()
            self.prey = PrivilegedHeuristicPreyPolicy()
        elif predator == "random":
            self.predator = RandomPolicy.for_predators(config, seed=seed + 10_000)
        elif predator == "checkpoint":
            if checkpoint is None:
                raise ValueError("checkpoint predator evaluation requires a checkpoint")
            payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
            policy_config = dict(payload["policy_config"])
            if int(policy_config["action_size"]) != PREDATOR_ACTION_SIZE:
                raise ValueError("checkpoint has the wrong predator action size")
            self.predator = ActorCritic(**policy_config).to(self.device)
            self.predator.load_state_dict(payload["policy_state_dict"])
            self.predator.eval()
        else:
            raise ValueError(f"unknown predator policy: {predator}")

    def act(self, environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
        prey_actions = self.prey.act(environment)
        if isinstance(self.predator, RandomPolicy):
            predator_actions = self.predator.act(environment.predator_alive)
        elif isinstance(
            self.predator,
            (LocalHeuristicPredatorPolicy, PrivilegedHeuristicPredatorPolicy),
        ):
            predator_actions = self.predator.act(environment)
        else:
            observations = environment.predator_observations
            if observations.shape[-1] != self.predator.observation_size:
                raise ValueError(
                    "checkpoint observation size does not match evaluation environment"
                )
            with torch.no_grad():
                tensor = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
                predator_actions = (
                    self.predator.actor(tensor).tanh().cpu().numpy().astype(np.float32)
                )
            predator_actions[~environment.predator_alive] = 0.0
        return prey_actions, predator_actions


def predator_factory(
    predator: str,
    *,
    checkpoint: Path | None = None,
    device: torch.device | str = "cpu",
) -> PolicyFactory:
    return lambda config, seed: PredatorEvaluationPair(
        config,
        predator=predator,
        seed=seed,
        checkpoint=checkpoint,
        device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate fish-tank policies across deterministic seeds"
    )
    parser.add_argument(
        "--policy",
        choices=(
            "random",
            "heuristic",
            "local-heuristic",
            "privileged-heuristic",
            "predator-random",
            "predator-heuristic",
            "predator-local-heuristic",
            "predator-privileged-heuristic",
            "predator-checkpoint",
        ),
        default="heuristic",
    )
    parser.add_argument(
        "--stage", choices=[stage.value for stage in CurriculumStage], default="ecosystem"
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--episode-seconds", type=float, default=180.0)
    parser.add_argument("--world-size", type=float, default=100.0)
    parser.add_argument("--prey", type=int, default=24)
    parser.add_argument("--predators", type=int, default=4)
    parser.add_argument("--food", type=int, default=80)
    parser.add_argument(
        "--ecology",
        action="store_true",
        help="evaluate gradual food replenishment and reproduction dynamics",
    )
    parser.add_argument("--food-spawn-rate", type=float)
    parser.add_argument("--prey-meal-threshold", type=int)
    parser.add_argument("--predator-capture-threshold", type=int)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--predator-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if arguments.episodes <= 0:
        parser.error("--episodes must be positive")
    base = EnvironmentConfig()
    ecology_overrides = (
        arguments.food_spawn_rate,
        arguments.prey_meal_threshold,
        arguments.predator_capture_threshold,
    )
    if not arguments.ecology and any(value is not None for value in ecology_overrides):
        parser.error("ecology rate and threshold options require --ecology")
    ecology = EcologyConfig()
    config = replace(
        base,
        stage=CurriculumStage(arguments.stage),
        episode_seconds=arguments.episode_seconds,
        world_size=arguments.world_size,
        population=replace(
            base.population,
            prey=arguments.prey,
            predators=arguments.predators,
            food=arguments.food,
        ),
        ecology=replace(
            ecology,
            enabled=arguments.ecology,
            food_spawn_rate_per_second=(
                ecology.food_spawn_rate_per_second
                if arguments.food_spawn_rate is None
                else arguments.food_spawn_rate
            ),
            prey_meals_per_offspring=(
                ecology.prey_meals_per_offspring
                if arguments.prey_meal_threshold is None
                else arguments.prey_meal_threshold
            ),
            predator_captures_per_offspring=(
                ecology.predator_captures_per_offspring
                if arguments.predator_capture_threshold is None
                else arguments.predator_capture_threshold
            ),
        ),
    )
    if arguments.policy == "random":
        factory = random_factory
    elif arguments.policy == "heuristic":
        factory = heuristic_factory
    elif arguments.policy == "local-heuristic":
        factory = local_heuristic_factory
    elif arguments.policy == "privileged-heuristic":
        factory = privileged_heuristic_factory
    else:
        predator = arguments.policy.removeprefix("predator-")
        if predator == "checkpoint" and arguments.predator_checkpoint is None:
            parser.error("--predator-checkpoint is required for predator-checkpoint")
        factory = predator_factory(
            predator,
            checkpoint=arguments.predator_checkpoint,
            device=arguments.device,
        )
    episodes, summary = evaluate(
        config,
        factory,
        policy_name=arguments.policy,
        seeds=list(range(arguments.seed_start, arguments.seed_start + arguments.episodes)),
    )
    report = {
        "protocol": 1,
        "config": asdict(config),
        "episodes": [asdict(episode) for episode in episodes],
        "summary": asdict(summary),
    }
    payload = json.dumps(report, indent=2)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
