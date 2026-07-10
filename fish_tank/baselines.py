"""Reproducible privileged and decentralized fish-tank baselines.

The ``Local*`` controllers are legitimate decentralized policies: actions are
derived exclusively from each fish's encoded observation and alive mask.  The
``Privileged*`` controllers retain the original full-state reference behavior
for historical report comparability.  Every controller returns fixed-capacity
arrays with zero actions in inactive agent slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .config import EnvironmentConfig
from .environment import FishTankEnvironment
from .schema import (
    ENTITY_FEATURE_SIZE,
    PREDATOR_ACTION_SIZE,
    PREY_ACTION_SIZE,
    SELF_FEATURE_SIZE,
)

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


class RandomPolicy:
    """A seeded shared policy producing independent uniform random actions."""

    def __init__(self, capacity: int, action_size: int, *, seed: int = 0):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        if action_size <= 0:
            raise ValueError("action_size must be positive")
        self.capacity = capacity
        self.action_size = action_size
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    @classmethod
    def for_prey(cls, config: EnvironmentConfig, *, seed: int = 0) -> RandomPolicy:
        return cls(config.population.max_prey, PREY_ACTION_SIZE, seed=seed)

    @classmethod
    def for_predators(cls, config: EnvironmentConfig, *, seed: int = 0) -> RandomPolicy:
        return cls(config.population.max_predators, PREDATOR_ACTION_SIZE, seed=seed)

    def reset(self, *, seed: int | None = None) -> None:
        """Restart the action sequence, optionally with a new seed."""

        if seed is not None:
            self.seed = seed
        self._rng = np.random.default_rng(self.seed)

    def act(self, alive: BoolArray | None = None) -> FloatArray:
        actions = self._rng.uniform(-1.0, 1.0, (self.capacity, self.action_size)).astype(np.float32)
        if alive is not None:
            mask = np.asarray(alive, dtype=np.bool_)
            if mask.shape != (self.capacity,):
                raise ValueError(f"alive mask must have shape {(self.capacity,)}, got {mask.shape}")
            actions[~mask] = 0.0
        return actions

    __call__ = act


@dataclass(slots=True)
class RandomPolicyPair:
    """Seeded random reference policies for both shared-policy populations."""

    prey: RandomPolicy
    predators: RandomPolicy

    @classmethod
    def from_config(cls, config: EnvironmentConfig, *, seed: int = 0) -> RandomPolicyPair:
        # Separate streams make each population reproducible even if the other
        # population is disabled or evaluated at a different cadence.
        return cls(
            prey=RandomPolicy.for_prey(config, seed=seed),
            predators=RandomPolicy.for_predators(config, seed=seed + 1),
        )

    def reset(self, *, seed: int | None = None) -> None:
        if seed is None:
            self.prey.reset()
            self.predators.reset()
        else:
            self.prey.reset(seed=seed)
            self.predators.reset(seed=seed + 1)

    def act(self, env: FishTankEnvironment) -> tuple[FloatArray, FloatArray]:
        return self.prey.act(env.prey_alive), self.predators.act(env.predator_alive)

    __call__ = act


def _wrap_angle(angle: FloatArray) -> FloatArray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _steering_actions(
    direction: FloatArray,
    yaw_pitch: FloatArray,
    alive: BoolArray,
    *,
    cruising_thrust: float,
) -> FloatArray:
    """Convert desired world-space headings to normalized thrust/yaw/pitch."""

    capacity = alive.shape[0]
    actions = np.zeros((capacity, PREY_ACTION_SIZE), dtype=np.float32)
    indexes = np.flatnonzero(alive)
    if indexes.size == 0:
        return actions

    desired = direction[indexes]
    length = np.linalg.norm(desired, axis=1)
    valid = length > 1e-6
    unit = np.zeros_like(desired)
    unit[valid] = desired[valid] / length[valid, None]
    desired_yaw = np.arctan2(unit[:, 2], unit[:, 0])
    desired_pitch = np.arcsin(np.clip(unit[:, 1], -1.0, 1.0))
    yaw_error = _wrap_angle(desired_yaw - yaw_pitch[indexes, 0])
    pitch_error = desired_pitch - yaw_pitch[indexes, 1]

    # Full steering is requested once a target is roughly 35 degrees off-axis.
    turn_scale = math.radians(35.0)
    actions[indexes, 1] = np.clip(yaw_error / turn_scale, -1.0, 1.0)
    actions[indexes, 2] = np.clip(pitch_error / turn_scale, -1.0, 1.0)
    alignment = np.cos(yaw_error) * np.cos(pitch_error)
    # Keep some forward motion while turning, but avoid accelerating hard in
    # almost exactly the wrong direction.
    actions[indexes, 0] = cruising_thrust * np.clip((alignment + 1.0) * 0.5, 0.12, 1.0)
    actions[indexes[~valid]] = 0.0
    return actions


def _wall_avoidance(env: FishTankEnvironment, positions: FloatArray, radius: float) -> FloatArray:
    """Return a smooth inward steering vector near the cube boundaries."""

    limit = env.config.world_size * 0.5 - radius
    margin = max(env.config.world_size * 0.12, radius * 4.0)
    clearance = limit - np.abs(positions)
    strength = np.clip((margin - clearance) / margin, 0.0, 1.0)
    return (-np.sign(positions) * strength).astype(np.float32)


def _normalized(vectors: FloatArray) -> FloatArray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, np.maximum(lengths, 1e-8), out=np.zeros_like(vectors))


def _local_search_direction(observations: FloatArray) -> FloatArray:
    """Return a deterministic scanning heading derived from self features."""

    # Local velocity, angular velocity, and asymmetric boundary clearances vary
    # across fish while remaining actor-visible. This avoids contradictory BC
    # labels that hidden slot IDs or per-environment random phases would create.
    phase = (
        observations[:, 0]
        + 0.71 * observations[:, 1]
        + 0.37 * observations[:, 3]
        - 0.29 * observations[:, 4]
        + observations[:, 9]
        - observations[:, 10]
        + 0.53 * (observations[:, 13] - observations[:, 14])
    )
    right = np.where(phase >= 0.0, 0.72, -0.72).astype(np.float32)
    up = (0.12 + 0.24 * np.tanh(3.0 * (observations[:, 12] - observations[:, 11]))).astype(
        np.float32
    )
    forward = np.ones(observations.shape[0], dtype=np.float32)
    return np.column_stack((right, up, forward)).astype(np.float32)


def _local_wall_avoidance(observations: FloatArray) -> FloatArray:
    """Decode six egocentric boundary clearances into an inward local vector."""

    # Observation features 9:15 are distances along right, left, up, down,
    # forward, and back, each normalized by world size.
    clearance = observations[:, 9:15]
    margin = np.float32(0.12)
    strength = np.clip((margin - clearance) / margin, 0.0, 1.0)
    return np.column_stack(
        (
            strength[:, 1] - strength[:, 0],
            strength[:, 3] - strength[:, 2],
            strength[:, 5] - strength[:, 4],
        )
    ).astype(np.float32)


def _local_steering_actions(
    desired: FloatArray,
    alive: BoolArray,
    *,
    cruising_thrust: float,
) -> FloatArray:
    """Convert local-frame ``[right, up, forward]`` headings to fish actions."""

    actions = np.zeros((alive.shape[0], PREY_ACTION_SIZE), dtype=np.float32)
    indexes = np.flatnonzero(alive)
    if not indexes.size:
        return actions
    headings = _normalized(desired[indexes])
    horizontal = np.sqrt(headings[:, 0] ** 2 + headings[:, 2] ** 2)
    yaw_error = np.arctan2(headings[:, 0], headings[:, 2])
    pitch_error = np.arctan2(headings[:, 1], horizontal)
    turn_scale = math.radians(35.0)
    actions[indexes, 1] = np.clip(yaw_error / turn_scale, -1.0, 1.0)
    actions[indexes, 2] = np.clip(pitch_error / turn_scale, -1.0, 1.0)
    alignment = np.clip(headings[:, 2], -1.0, 1.0)
    actions[indexes, 0] = cruising_thrust * np.clip((alignment + 1.0) * 0.5, 0.12, 1.0)
    return actions


def _entity_slots(
    observations: FloatArray, *, offset: int, slots: int
) -> FloatArray:
    start = SELF_FEATURE_SIZE + offset * ENTITY_FEATURE_SIZE
    end = start + slots * ENTITY_FEATURE_SIZE
    return observations[:, start:end].reshape(observations.shape[0], slots, ENTITY_FEATURE_SIZE)


def _nearest_visible(slots: FloatArray) -> tuple[NDArray[np.intp], BoolArray]:
    visible = slots[:, :, 15] > 0.5
    distance = np.where(visible, slots[:, :, 6], np.inf)
    nearest = np.argmin(distance, axis=1).astype(np.intp)
    found = np.any(visible, axis=1)
    return nearest, found


class LocalHeuristicPreyPolicy:
    """Forage, flee, search, and avoid walls using only local observations."""

    def act(self, env: FishTankEnvironment) -> FloatArray:
        observations = env.prey_observations
        capacity = observations.shape[0]
        desired = _local_search_direction(observations)
        sensors = env.config.sensors
        maximum_speed = max(
            env.config.movement.prey_max_speed,
            env.config.movement.predator_max_speed,
        )
        food_slots = _entity_slots(observations, offset=0, slots=sensors.food_slots)
        food_index, food_visible = _nearest_visible(food_slots)
        rows = np.arange(capacity)
        if np.any(food_visible):
            chosen = food_slots[rows[food_visible], food_index[food_visible]]
            desired[food_visible] = chosen[:, 0:3] * env.config.sensors.prey_vision_distance

        predator_offset = sensors.food_slots + sensors.prey_slots
        predator_slots = _entity_slots(
            observations,
            offset=predator_offset,
            slots=sensors.predator_slots,
        )
        predator_index, predator_visible = _nearest_visible(predator_slots)
        if np.any(predator_visible):
            threat = predator_slots[rows[predator_visible], predator_index[predator_visible]]
            relative_position = threat[:, 0:3] * env.config.sensors.prey_vision_distance
            relative_velocity = threat[:, 3:6] * maximum_speed
            desired[predator_visible] = -(relative_position + 0.35 * relative_velocity)

        desired = _normalized(desired) + 1.8 * _local_wall_avoidance(observations)
        actions = _local_steering_actions(
            desired,
            env.prey_alive,
            cruising_thrust=0.82,
        )
        # This uses only normalized self energy (feature 5), never global state.
        alive = env.prey_alive
        actions[alive, 0] *= np.clip(1.15 - 0.35 * observations[alive, 5], 0.7, 1.0)
        return actions

    __call__ = act


class LocalHeuristicPredatorPolicy:
    """Search and intercept visible prey using only local observations."""

    def act(self, env: FishTankEnvironment) -> FloatArray:
        observations = env.predator_observations
        capacity = observations.shape[0]
        desired = _local_search_direction(observations)
        sensors = env.config.sensors
        prey_offset = sensors.food_slots
        prey_slots = _entity_slots(observations, offset=prey_offset, slots=sensors.prey_slots)
        target_index, target_visible = _nearest_visible(prey_slots)
        rows = np.arange(capacity)
        target = prey_slots[rows, target_index]
        if np.any(target_visible):
            maximum_speed = max(
                env.config.movement.prey_max_speed,
                env.config.movement.predator_max_speed,
            )
            visible_target = target[target_visible]
            relative_position = (
                visible_target[:, 0:3] * env.config.sensors.predator_vision_distance
            )
            relative_velocity = visible_target[:, 3:6] * maximum_speed
            distance = visible_target[:, 6] * env.config.sensors.predator_vision_distance
            lookahead = np.clip(
                distance / env.config.movement.predator_max_speed,
                0.0,
                1.5,
            )
            desired[target_visible] = relative_position + relative_velocity * lookahead[:, None]

        desired = _normalized(desired) + 1.8 * _local_wall_avoidance(observations)
        movement = _local_steering_actions(
            desired,
            env.predator_alive,
            cruising_thrust=0.9,
        )
        actions = np.zeros((capacity, PREDATOR_ACTION_SIZE), dtype=np.float32)
        actions[:, :PREY_ACTION_SIZE] = movement
        actions[env.predator_alive, 3] = -1.0
        # Slot feature 13 already combines attack range and forward-cone tests;
        # self feature 8 is normalized cooldown. Both are local observations.
        can_attack = target_visible & (target[:, 13] > 0.5) & (observations[:, 8] <= 0.0)
        actions[can_attack & env.predator_alive, 3] = 1.0
        return actions

    __call__ = act


class PrivilegedHeuristicPreyPolicy:
    """Forage toward nearby food and flee predators that get close."""

    def act(self, env: FishTankEnvironment) -> FloatArray:
        capacity = env.config.population.max_prey
        desired = np.zeros((capacity, 3), dtype=np.float32)
        prey = np.flatnonzero(env.prey_alive)
        food = np.flatnonzero(env.food_active)
        predators = np.flatnonzero(env.predator_alive)

        if prey.size and food.size:
            delta = env.food_position[food][None, :, :] - env.prey_position[prey, None, :]
            distance_squared = np.einsum("pfi,pfi->pf", delta, delta)
            nearest = np.argmin(distance_squared, axis=1)
            desired[prey] = delta[np.arange(prey.size), nearest]

        if prey.size and predators.size:
            away = env.prey_position[prey, None, :] - env.predator_position[predators][None, :, :]
            distance_squared = np.sum(away * away, axis=2)
            nearest = np.argmin(distance_squared, axis=1)
            nearest_away = away[np.arange(prey.size), nearest]
            distance = np.sqrt(distance_squared[np.arange(prey.size), nearest])
            danger_range = env.config.sensors.prey_vision_distance * 0.55
            danger = distance < danger_range
            # Fleeing overrides foraging; a small velocity compensation helps
            # the controller escape the predator's projected path.
            if np.any(danger):
                endangered = prey[danger]
                predator_indexes = predators[nearest[danger]]
                desired[endangered] = (
                    nearest_away[danger] - 0.35 * env.predator_velocity[predator_indexes]
                )

        desired = _normalized(desired)
        desired += 1.8 * _wall_avoidance(env, env.prey_position, env.config.fish.prey_radius)
        actions = _steering_actions(
            desired, env.prey_yaw_pitch, env.prey_alive, cruising_thrust=0.82
        )
        # Low-energy prey commit more strongly to reaching food.
        actions[env.prey_alive, 0] *= np.clip(
            1.15 - 0.35 * env.prey_energy[env.prey_alive], 0.7, 1.0
        )
        return actions

    __call__ = act


class PrivilegedHeuristicPredatorPolicy:
    """Lead the nearest prey and attack only when a capture can succeed."""

    def act(self, env: FishTankEnvironment) -> FloatArray:
        capacity = env.config.population.max_predators
        desired = np.zeros((capacity, 3), dtype=np.float32)
        predators = np.flatnonzero(env.predator_alive)
        prey = np.flatnonzero(env.prey_alive)
        target = np.full(capacity, -1, dtype=np.intp)

        if predators.size and prey.size:
            delta = env.prey_position[prey][None, :, :] - env.predator_position[predators, None, :]
            distance_squared = np.sum(delta * delta, axis=2)
            nearest = np.argmin(distance_squared, axis=1)
            targets = prey[nearest]
            target[predators] = targets
            distance = np.sqrt(distance_squared[np.arange(predators.size), nearest])
            lookahead = np.clip(distance / env.config.movement.predator_max_speed, 0.0, 1.5)
            intercept = env.prey_position[targets] + env.prey_velocity[targets] * lookahead[:, None]
            desired[predators] = intercept - env.predator_position[predators]

        desired = _normalized(desired)
        desired += 1.8 * _wall_avoidance(
            env, env.predator_position, env.config.fish.predator_radius
        )
        movement = _steering_actions(
            desired, env.predator_yaw_pitch, env.predator_alive, cruising_thrust=0.9
        )
        actions = np.zeros((capacity, PREDATOR_ACTION_SIZE), dtype=np.float32)
        actions[:, :PREY_ACTION_SIZE] = movement
        # Use the full continuous-action range for the binary-like attack label.
        # Zero is threshold-inactive but is a poor Gaussian policy target because
        # moderate exploration variance crosses the positive attack threshold.
        actions[predators, 3] = -1.0

        hunters = predators[target[predators] >= 0]
        if hunters.size:
            targets = target[hunters]
            relative = env.prey_position[targets] - env.predator_position[hunters]
            distance = np.linalg.norm(relative, axis=1)
            direction = relative / np.maximum(distance[:, None], 1e-8)
            yaw_pitch = env.predator_yaw_pitch[hunters]
            cp = np.cos(yaw_pitch[:, 1])
            forward = np.column_stack(
                (
                    cp * np.cos(yaw_pitch[:, 0]),
                    np.sin(yaw_pitch[:, 1]),
                    cp * np.sin(yaw_pitch[:, 0]),
                )
            )
            cone_cosine = math.cos(math.radians(env.config.fish.attack_cone_degrees / 2.0))
            can_capture = (
                (distance <= env.config.fish.attack_radius)
                & (np.sum(direction * forward, axis=1) >= cone_cosine)
                & (env.predator_attack_cooldown[hunters] <= 0.0)
            )
            actions[hunters[can_capture], 3] = 1.0
        return actions

    __call__ = act


@dataclass(slots=True)
class PrivilegedHeuristicPolicyPair:
    prey: PrivilegedHeuristicPreyPolicy = field(default_factory=PrivilegedHeuristicPreyPolicy)
    predators: PrivilegedHeuristicPredatorPolicy = field(
        default_factory=PrivilegedHeuristicPredatorPolicy
    )

    def act(self, env: FishTankEnvironment) -> tuple[FloatArray, FloatArray]:
        return self.prey.act(env), self.predators.act(env)

    __call__ = act


@dataclass(slots=True)
class LocalHeuristicPolicyPair:
    prey: LocalHeuristicPreyPolicy = field(default_factory=LocalHeuristicPreyPolicy)
    predators: LocalHeuristicPredatorPolicy = field(default_factory=LocalHeuristicPredatorPolicy)

    @classmethod
    def seeded(cls, seed: int) -> LocalHeuristicPolicyPair:
        # Kept as a factory-compatible constructor. The policies are stateless
        # deterministic functions, so their sequence is seed-independent.
        del seed
        return cls()

    def act(self, env: FishTankEnvironment) -> tuple[FloatArray, FloatArray]:
        return self.prey.act(env), self.predators.act(env)

    __call__ = act


# Backwards-compatible names retain the historical privileged baseline. New
# training/evaluation code should choose Local or Privileged explicitly.
HeuristicPreyPolicy = PrivilegedHeuristicPreyPolicy
HeuristicPredatorPolicy = PrivilegedHeuristicPredatorPolicy
HeuristicPolicyPair = PrivilegedHeuristicPolicyPair


def random_policy_pair(config: EnvironmentConfig, *, seed: int = 0) -> RandomPolicyPair:
    """Convenience constructor retained as a simple functional API."""

    return RandomPolicyPair.from_config(config, seed=seed)


__all__ = [
    "HeuristicPolicyPair",
    "HeuristicPredatorPolicy",
    "HeuristicPreyPolicy",
    "LocalHeuristicPolicyPair",
    "LocalHeuristicPredatorPolicy",
    "LocalHeuristicPreyPolicy",
    "PrivilegedHeuristicPolicyPair",
    "PrivilegedHeuristicPredatorPolicy",
    "PrivilegedHeuristicPreyPolicy",
    "RandomPolicy",
    "RandomPolicyPair",
    "random_policy_pair",
]
