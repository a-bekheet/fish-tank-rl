from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class CurriculumStage(StrEnum):
    FORAGING = "foraging"
    ECOSYSTEM = "ecosystem"


class FoodDistribution(StrEnum):
    UNIFORM = "uniform"
    CLUSTERED = "clustered"
    DEPTH_BIASED = "depth_biased"


@dataclass(frozen=True, slots=True)
class PopulationConfig:
    prey: int = 24
    predators: int = 4
    food: int = 80
    max_prey: int = 128
    max_predators: int = 32
    max_food: int = 120


@dataclass(frozen=True, slots=True)
class SensorConfig:
    horizontal_fov_degrees: float = 140.0
    vertical_fov_degrees: float = 100.0
    prey_vision_distance: float = 32.0
    predator_vision_distance: float = 40.0
    proximity_radius: float = 2.0
    food_slots: int = 8
    prey_slots: int = 6
    predator_slots: int = 4
    observation_noise_std: float = 0.0


@dataclass(frozen=True, slots=True)
class MovementConfig:
    prey_max_speed: float = 12.0
    predator_max_speed: float = 13.5
    prey_acceleration: float = 20.0
    predator_acceleration: float = 22.0
    prey_turn_rate: float = 2.8
    predator_turn_rate: float = 2.4
    linear_drag: float = 0.55
    maximum_pitch_degrees: float = 85.0


@dataclass(frozen=True, slots=True)
class EnergyConfig:
    initial: float = 1.0
    maximum: float = 1.0
    baseline_cost: float = 0.003
    velocity_squared_cost: float = 0.004
    acceleration_squared_cost: float = 0.006
    attack_cost: float = 0.025
    food_gain: float = 0.22
    prey_capture_gain: float = 0.48


@dataclass(frozen=True, slots=True)
class FoodConfig:
    radius: float = 0.45
    drift_strength: float = 0.55
    drift_damping: float = 0.8
    lifetime_seconds: float = 80.0
    spatial_distribution: FoodDistribution = FoodDistribution.UNIFORM
    cluster_count: int = 4
    cluster_spread_fraction: float = 0.07
    depth_bias_exponent: float = 2.5


@dataclass(frozen=True, slots=True)
class EcologyConfig:
    """Optional continuous-population dynamics for long-running simulations.

    Disabled by default so episodic RL experiments retain their original instant
    food replacement and no-birth semantics.
    """

    enabled: bool = False
    food_spawn_rate_per_second: float = 2.0
    prey_meals_per_offspring: int = 4
    predator_captures_per_offspring: int = 2
    prey_parent_min_energy: float = 0.65
    predator_parent_min_energy: float = 0.65
    prey_parent_energy_cost: float = 0.3
    predator_parent_energy_cost: float = 0.35
    prey_offspring_energy_fraction: float = 0.5
    predator_offspring_energy_fraction: float = 0.5
    offspring_spawn_jitter: float = 1.5
    trait_mutation_enabled: bool = False
    trait_mutation_std: float = 0.05
    trait_multiplier_min: float = 0.75
    trait_multiplier_max: float = 1.25


@dataclass(frozen=True, slots=True)
class FishConfig:
    prey_radius: float = 0.65
    predator_radius: float = 0.9
    attack_radius: float = 2.4
    attack_cone_degrees: float = 55.0
    attack_threshold: float = 0.5
    attack_cooldown_seconds: float = 1.0


@dataclass(frozen=True, slots=True)
class RewardConfig:
    food: float = 1.0
    food_approach_potential: float = 0.2
    prey_evasion_potential: float = 0.1
    prey_survival_per_second: float = 0.01
    prey_death: float = -1.0
    predator_capture: float = 2.0
    predator_approach_potential: float = 0.2
    predator_survival_per_second: float = 0.005
    predator_death: float = -1.0
    failed_attack: float = -0.02


@dataclass(frozen=True, slots=True)
class EnvironmentConfig:
    world_size: float = 100.0
    physics_hz: int = 60
    episode_seconds: float = 180.0
    seed: int = 1
    stage: CurriculumStage = CurriculumStage.ECOSYSTEM
    population: PopulationConfig = field(default_factory=PopulationConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    movement: MovementConfig = field(default_factory=MovementConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    food: FoodConfig = field(default_factory=FoodConfig)
    ecology: EcologyConfig = field(default_factory=EcologyConfig)
    fish: FishConfig = field(default_factory=FishConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)

    @property
    def delta_time(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def max_steps(self) -> int:
        return round(self.episode_seconds * self.physics_hz)

    @property
    def predator_enabled(self) -> bool:
        return self.stage == CurriculumStage.ECOSYSTEM

    def __post_init__(self) -> None:
        pop = self.population
        counts = (pop.prey, pop.predators, pop.food)
        capacities = (pop.max_prey, pop.max_predators, pop.max_food)
        if any(value < 0 for value in counts) or any(value <= 0 for value in capacities):
            raise ValueError("population counts must be nonnegative and capacities positive")
        if any(count > capacity for count, capacity in zip(counts, capacities, strict=True)):
            raise ValueError("initial population exceeds capacity")
        if self.world_size <= 0 or self.physics_hz <= 0 or self.episode_seconds <= 0:
            raise ValueError("world size, physics rate, and episode duration must be positive")
        if not 0 < self.sensors.horizontal_fov_degrees <= 360:
            raise ValueError("horizontal FOV must be in (0, 360]")
        if not 0 < self.sensors.vertical_fov_degrees <= 180:
            raise ValueError("vertical FOV must be in (0, 180]")
        if self.sensors.observation_noise_std < 0:
            raise ValueError("observation noise standard deviation must be nonnegative")
        if self.energy.maximum <= 0 or not 0 < self.energy.initial <= self.energy.maximum:
            raise ValueError("initial energy must be in (0, maximum]")
        if max(self.fish.prey_radius, self.fish.predator_radius, self.food.radius) >= self.world_size / 2:
            raise ValueError("entity radii must be smaller than half the world")
        if self.fish.attack_cooldown_seconds <= 0:
            raise ValueError("attack cooldown must be positive")
        try:
            FoodDistribution(self.food.spatial_distribution)
        except ValueError as error:
            raise ValueError("unsupported food spatial distribution") from error
        if self.food.cluster_count <= 0 or self.food.cluster_spread_fraction <= 0:
            raise ValueError("food cluster count and spread must be positive")
        if self.food.depth_bias_exponent <= 0:
            raise ValueError("food depth bias exponent must be positive")
        ecology = self.ecology
        if ecology.food_spawn_rate_per_second <= 0:
            raise ValueError("ecology food spawn rate must be positive")
        if ecology.prey_meals_per_offspring <= 0 or ecology.predator_captures_per_offspring <= 0:
            raise ValueError("ecology reproduction thresholds must be positive")
        energy_values = (
            ecology.prey_parent_min_energy,
            ecology.predator_parent_min_energy,
            ecology.prey_parent_energy_cost,
            ecology.predator_parent_energy_cost,
        )
        if any(value < 0 or value > self.energy.maximum for value in energy_values):
            raise ValueError("ecology parent energy values must be within energy capacity")
        if (
            ecology.prey_parent_min_energy < ecology.prey_parent_energy_cost
            or ecology.predator_parent_min_energy < ecology.predator_parent_energy_cost
        ):
            raise ValueError("ecology parent minimum energy must cover reproduction cost")
        fractions = (
            ecology.prey_offspring_energy_fraction,
            ecology.predator_offspring_energy_fraction,
        )
        if any(value <= 0 or value > 1 for value in fractions):
            raise ValueError("ecology offspring energy fractions must be in (0, 1]")
        if ecology.offspring_spawn_jitter < 0:
            raise ValueError("ecology offspring spawn jitter must be nonnegative")
        if ecology.trait_mutation_std < 0:
            raise ValueError("ecology trait mutation standard deviation must be nonnegative")
        if (
            ecology.trait_multiplier_min <= 0
            or ecology.trait_multiplier_max < ecology.trait_multiplier_min
            or not ecology.trait_multiplier_min <= 1.0 <= ecology.trait_multiplier_max
        ):
            raise ValueError(
                "ecology trait multiplier bounds must be positive, ordered, and include 1"
            )
