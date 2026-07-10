from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
from numpy.typing import NDArray

from .config import EnvironmentConfig, FoodDistribution
from .schema import (
    ENTITY_FEATURE_SIZE,
    PREDATOR_ACTION_SIZE,
    PREY_ACTION_SIZE,
    SELF_FEATURE_SIZE,
    EntityKind,
    StepResult,
)

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


class FishTankEnvironment:
    """Fixed-capacity, headless 3D predator-prey environment.

    State lives in contiguous NumPy arrays. Policies receive fixed-shape arrays
    plus alive masks, allowing shared-policy batching without per-agent objects.
    """

    def __init__(self, config: EnvironmentConfig | None = None):
        self.config = config or EnvironmentConfig()
        pop = self.config.population
        if pop.food > pop.max_food or pop.prey > pop.max_prey or pop.predators > pop.max_predators:
            raise ValueError("initial population exceeds configured capacity")

        self.rng = np.random.default_rng(self.config.seed)
        self.step_count = 0
        self.food_consumed = 0
        self.captures = 0
        self.failed_attacks = 0
        self.prey_births = 0
        self.predator_births = 0
        self.food_spawn_accumulator = 0.0

        self.prey_position = np.zeros((pop.max_prey, 3), dtype=np.float32)
        self.prey_velocity = np.zeros_like(self.prey_position)
        self.prey_yaw_pitch = np.zeros((pop.max_prey, 2), dtype=np.float32)
        self.prey_angular_velocity = np.zeros_like(self.prey_yaw_pitch)
        self.prey_energy = np.zeros(pop.max_prey, dtype=np.float32)
        self.prey_thrust = np.zeros(pop.max_prey, dtype=np.float32)
        self.prey_alive = np.zeros(pop.max_prey, dtype=np.bool_)
        self.prey_meal_reserve = np.zeros(pop.max_prey, dtype=np.int32)
        self.prey_max_speed_multiplier = np.ones(pop.max_prey, dtype=np.float32)
        self.prey_radius_multiplier = np.ones(pop.max_prey, dtype=np.float32)
        self.prey_vision_range_multiplier = np.ones(pop.max_prey, dtype=np.float32)

        self.predator_position = np.zeros((pop.max_predators, 3), dtype=np.float32)
        self.predator_velocity = np.zeros_like(self.predator_position)
        self.predator_yaw_pitch = np.zeros((pop.max_predators, 2), dtype=np.float32)
        self.predator_angular_velocity = np.zeros_like(self.predator_yaw_pitch)
        self.predator_energy = np.zeros(pop.max_predators, dtype=np.float32)
        self.predator_thrust = np.zeros(pop.max_predators, dtype=np.float32)
        self.predator_attack_cooldown = np.zeros(pop.max_predators, dtype=np.float32)
        self.predator_alive = np.zeros(pop.max_predators, dtype=np.bool_)
        self.predator_capture_reserve = np.zeros(pop.max_predators, dtype=np.int32)
        self.predator_max_speed_multiplier = np.ones(pop.max_predators, dtype=np.float32)
        self.predator_radius_multiplier = np.ones(pop.max_predators, dtype=np.float32)
        self.predator_vision_range_multiplier = np.ones(pop.max_predators, dtype=np.float32)

        self.food_position = np.zeros((pop.max_food, 3), dtype=np.float32)
        self.food_velocity = np.zeros_like(self.food_position)
        self.food_age = np.zeros(pop.max_food, dtype=np.float32)
        self.food_active = np.zeros(pop.max_food, dtype=np.bool_)
        self.food_cluster_centers = np.empty((0, 3), dtype=np.float32)

        slots = self.config.sensors
        self.observation_size = SELF_FEATURE_SIZE + ENTITY_FEATURE_SIZE * (
            slots.food_slots + slots.prey_slots + slots.predator_slots
        )
        self.prey_observations = np.zeros((pop.max_prey, self.observation_size), dtype=np.float32)
        self.predator_observations = np.zeros(
            (pop.max_predators, self.observation_size), dtype=np.float32
        )
        self.prey_rewards = np.zeros(pop.max_prey, dtype=np.float32)
        self.predator_rewards = np.zeros(pop.max_predators, dtype=np.float32)
        self.prey_last_actions = np.zeros((pop.max_prey, PREY_ACTION_SIZE), dtype=np.float32)
        self.predator_last_actions = np.zeros(
            (pop.max_predators, PREDATOR_ACTION_SIZE), dtype=np.float32
        )
        self.reset()

    def reset(self, *, seed: int | None = None) -> StepResult:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = self.food_consumed = self.captures = self.failed_attacks = 0
        self.prey_births = self.predator_births = 0
        self.food_spawn_accumulator = 0.0
        self.prey_alive.fill(False)
        self.predator_alive.fill(False)
        self.food_active.fill(False)
        self.prey_meal_reserve.fill(0)
        self.predator_capture_reserve.fill(0)
        self.prey_max_speed_multiplier.fill(1)
        self.prey_radius_multiplier.fill(1)
        self.prey_vision_range_multiplier.fill(1)
        self.predator_max_speed_multiplier.fill(1)
        self.predator_radius_multiplier.fill(1)
        self.predator_vision_range_multiplier.fill(1)
        self.prey_alive[: self.config.population.prey] = True
        if self.config.predator_enabled:
            self.predator_alive[: self.config.population.predators] = True
        self.food_active[: self.config.population.food] = True

        self._initialize_fish(
            self.prey_alive,
            self.prey_position,
            self.prey_velocity,
            self.prey_yaw_pitch,
            self.prey_energy,
            self.config.fish.prey_radius,
        )
        self._initialize_fish(
            self.predator_alive,
            self.predator_position,
            self.predator_velocity,
            self.predator_yaw_pitch,
            self.predator_energy,
            self.config.fish.predator_radius,
        )
        self.prey_angular_velocity.fill(0)
        self.predator_angular_velocity.fill(0)
        self.prey_thrust.fill(0)
        self.predator_thrust.fill(0)
        self.predator_attack_cooldown.fill(0)
        self.prey_rewards.fill(0)
        self.predator_rewards.fill(0)
        self.prey_last_actions.fill(0)
        self.predator_last_actions.fill(0)
        self._initialize_food_distribution()
        for index in np.flatnonzero(self.food_active):
            self._respawn_food(int(index))
        self._encode_all_observations()
        return self._result(terminated=False, truncated=False)

    def step(
        self, prey_actions: FloatArray, predator_actions: FloatArray | None = None
    ) -> StepResult:
        previous_prey_alive = self.prey_alive.copy()
        previous_predator_alive = self.predator_alive.copy()
        prey_actions = self._validated_actions(
            prey_actions, self.config.population.max_prey, PREY_ACTION_SIZE, "prey"
        )
        if predator_actions is None:
            predator_actions = np.zeros(
                (self.config.population.max_predators, PREDATOR_ACTION_SIZE), dtype=np.float32
            )
        predator_actions = self._validated_actions(
            predator_actions,
            self.config.population.max_predators,
            PREDATOR_ACTION_SIZE,
            "predator",
        )
        self.prey_last_actions[:] = prey_actions
        self.predator_last_actions[:] = predator_actions
        self.prey_rewards.fill(0)
        self.predator_rewards.fill(0)
        previous_food_potential = self._food_potential()
        previous_evasion_potential = self._prey_evasion_potential()
        previous_pursuit_potential = self._predator_pursuit_potential()
        prey_acceleration = self._move_fish(
            actions=prey_actions,
            alive=self.prey_alive,
            position=self.prey_position,
            velocity=self.prey_velocity,
            yaw_pitch=self.prey_yaw_pitch,
            angular_velocity=self.prey_angular_velocity,
            thrust_state=self.prey_thrust,
            max_speed=self.config.movement.prey_max_speed,
            acceleration=self.config.movement.prey_acceleration,
            turn_rate=self.config.movement.prey_turn_rate,
            radius=self.config.fish.prey_radius,
            speed_multiplier=self.prey_max_speed_multiplier,
            radius_multiplier=self.prey_radius_multiplier,
        )
        predator_acceleration = self._move_fish(
            actions=predator_actions,
            alive=self.predator_alive,
            position=self.predator_position,
            velocity=self.predator_velocity,
            yaw_pitch=self.predator_yaw_pitch,
            angular_velocity=self.predator_angular_velocity,
            thrust_state=self.predator_thrust,
            max_speed=self.config.movement.predator_max_speed,
            acceleration=self.config.movement.predator_acceleration,
            turn_rate=self.config.movement.predator_turn_rate,
            radius=self.config.fish.predator_radius,
            speed_multiplier=self.predator_max_speed_multiplier,
            radius_multiplier=self.predator_radius_multiplier,
        )
        self._move_food()
        self._consume_food()
        if self.config.predator_enabled:
            self._resolve_attacks(predator_actions[:, 3])
        self._update_energy(prey_acceleration, predator_acceleration)
        self._reset_inactive_traits()
        if self.config.ecology.enabled:
            # A slot that died this step remains dead for the returned transition.
            # This preserves terminal masks and prevents recurrent state leakage
            # from the deceased fish into a same-step newborn.
            self._reproduce(
                prey_eligible_vacancies=~previous_prey_alive,
                predator_eligible_vacancies=~previous_predator_alive,
            )
            self._spawn_food_over_time()
        self.step_count += 1
        self._encode_all_observations()
        self._apply_food_approach_reward(previous_food_potential)
        self._apply_predator_prey_potential_rewards(
            previous_evasion_potential, previous_pursuit_potential
        )

        no_prey = not bool(np.any(self.prey_alive))
        no_predators = self.config.predator_enabled and not bool(np.any(self.predator_alive))
        terminated = no_prey or no_predators
        truncated = self.step_count >= self.config.max_steps
        return self._result(
            terminated=terminated,
            truncated=truncated,
            prey_died=previous_prey_alive & ~self.prey_alive,
            predator_died=previous_predator_alive & ~self.predator_alive,
        )

    def _validated_actions(
        self, actions: FloatArray, capacity: int, width: int, label: str
    ) -> FloatArray:
        result = np.asarray(actions, dtype=np.float32)
        if result.shape != (capacity, width):
            raise ValueError(
                f"{label} actions must have shape {(capacity, width)}, got {result.shape}"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{label} actions must contain only finite values")
        return np.clip(result, -1.0, 1.0)

    def _food_potential(self) -> FloatArray:
        """Potential from the nearest visible food; zero when no food is perceived."""
        potential = np.zeros(self.config.population.max_prey, dtype=np.float32)
        if self.config.sensors.food_slots == 0:
            return potential
        first_food = SELF_FEATURE_SIZE
        distance = self.prey_observations[:, first_food + 6]
        visible = self.prey_observations[:, first_food + 15] == 1
        potential[visible] = 1.0 - np.clip(distance[visible], 0.0, 1.0)
        return potential

    def _prey_evasion_potential(self) -> FloatArray:
        first_predator = SELF_FEATURE_SIZE + ENTITY_FEATURE_SIZE * (
            self.config.sensors.food_slots + self.config.sensors.prey_slots
        )
        return self._category_potential(
            self.prey_observations,
            first_predator,
            toward=False,
            slots=self.config.sensors.predator_slots,
        )

    def _predator_pursuit_potential(self) -> FloatArray:
        first_prey = SELF_FEATURE_SIZE + ENTITY_FEATURE_SIZE * self.config.sensors.food_slots
        return self._category_potential(
            self.predator_observations,
            first_prey,
            toward=True,
            slots=self.config.sensors.prey_slots,
        )

    @staticmethod
    def _category_potential(
        observations: FloatArray, offset: int, *, toward: bool, slots: int
    ) -> FloatArray:
        default = 0.0 if toward else 1.0
        potential = np.full(observations.shape[0], default, dtype=np.float32)
        if slots == 0:
            return potential
        distance = observations[:, offset + 6]
        visible = observations[:, offset + 15] == 1
        normalized = np.clip(distance[visible], 0.0, 1.0)
        potential[visible] = 1.0 - normalized if toward else normalized
        return potential

    def _apply_food_approach_reward(self, previous_potential: FloatArray) -> None:
        coefficient = self.config.rewards.food_approach_potential
        if coefficient == 0:
            return
        current_potential = self._food_potential()
        self.prey_rewards[self.prey_alive] += coefficient * (
            current_potential[self.prey_alive] - previous_potential[self.prey_alive]
        )

    def _apply_predator_prey_potential_rewards(
        self, previous_evasion: FloatArray, previous_pursuit: FloatArray
    ) -> None:
        evasion = self.config.rewards.prey_evasion_potential
        pursuit = self.config.rewards.predator_approach_potential
        if evasion:
            current = self._prey_evasion_potential()
            self.prey_rewards[self.prey_alive] += evasion * (
                current[self.prey_alive] - previous_evasion[self.prey_alive]
            )
        if pursuit:
            current = self._predator_pursuit_potential()
            self.predator_rewards[self.predator_alive] += pursuit * (
                current[self.predator_alive] - previous_pursuit[self.predator_alive]
            )

    def _initialize_fish(
        self,
        alive: BoolArray,
        positions: FloatArray,
        velocities: FloatArray,
        yaw_pitch: FloatArray,
        energy: FloatArray,
        radius: float,
    ) -> None:
        positions.fill(0)
        velocities.fill(0)
        yaw_pitch.fill(0)
        energy.fill(0)
        indexes = np.flatnonzero(alive)
        if indexes.size == 0:
            return
        limit = self.config.world_size / 2 - radius
        positions[indexes] = self.rng.uniform(-limit, limit, size=(indexes.size, 3))
        yaw_pitch[indexes, 0] = self.rng.uniform(-math.pi, math.pi, size=indexes.size)
        yaw_pitch[indexes, 1] = self.rng.uniform(-0.35, 0.35, size=indexes.size)
        energy[indexes] = self.config.energy.initial

    def _move_fish(
        self,
        *,
        actions: FloatArray,
        alive: BoolArray,
        position: FloatArray,
        velocity: FloatArray,
        yaw_pitch: FloatArray,
        angular_velocity: FloatArray,
        thrust_state: FloatArray,
        max_speed: float,
        acceleration: float,
        turn_rate: float,
        radius: float,
        speed_multiplier: FloatArray,
        radius_multiplier: FloatArray,
    ) -> FloatArray:
        indexes = np.flatnonzero(alive)
        acceleration_vectors = np.zeros_like(position)
        if indexes.size == 0:
            return acceleration_vectors
        delta = self.config.delta_time
        thrust_state[indexes] = actions[indexes, 0]
        angular_velocity[indexes] = actions[indexes, 1:3] * turn_rate
        yaw_pitch[indexes] += angular_velocity[indexes] * delta
        pitch_limit = math.radians(self.config.movement.maximum_pitch_degrees)
        yaw_pitch[indexes, 0] = (yaw_pitch[indexes, 0] + math.pi) % (2 * math.pi) - math.pi
        yaw_pitch[indexes, 1] = np.clip(yaw_pitch[indexes, 1], -pitch_limit, pitch_limit)
        forward = self._forward(yaw_pitch[indexes])
        effective_acceleration = acceleration * speed_multiplier[indexes]
        acceleration_vectors[indexes] = forward * (
            actions[indexes, 0] * effective_acceleration
        )[:, None]
        velocity[indexes] += acceleration_vectors[indexes] * delta
        velocity[indexes] *= math.exp(-self.config.movement.linear_drag * delta)
        speed = np.linalg.norm(velocity[indexes], axis=1)
        effective_max_speed = max_speed * speed_multiplier[indexes]
        too_fast = speed > effective_max_speed
        if np.any(too_fast):
            fast_indexes = indexes[too_fast]
            velocity[fast_indexes] *= (
                effective_max_speed[too_fast] / speed[too_fast]
            )[:, None]
        position[indexes] += velocity[indexes] * delta
        self._reflect(
            position,
            velocity,
            yaw_pitch,
            indexes,
            radius * radius_multiplier,
        )
        return acceleration_vectors

    def _reflect(
        self,
        position: FloatArray,
        velocity: FloatArray,
        yaw_pitch: FloatArray,
        indexes: NDArray[np.intp],
        radii: FloatArray,
    ) -> None:
        limit = self.config.world_size / 2 - radii
        collided: list[NDArray[np.intp]] = []
        for axis in range(3):
            high = indexes[position[indexes, axis] > limit[indexes]]
            low = indexes[position[indexes, axis] < -limit[indexes]]
            if high.size:
                position[high, axis] = limit[high]
                velocity[high, axis] = -np.abs(velocity[high, axis])
                collided.append(high)
            if low.size:
                position[low, axis] = -limit[low]
                velocity[low, axis] = np.abs(velocity[low, axis])
                collided.append(low)
        if not collided:
            return
        # Re-align only colliding fish; ordinary inertia must not overwrite yaw/pitch actions.
        reflected = np.unique(np.concatenate(collided))
        speed = np.linalg.norm(velocity[reflected], axis=1)
        moving = reflected[speed > 1e-5]
        if moving.size:
            vectors = velocity[moving] / np.linalg.norm(velocity[moving], axis=1)[:, None]
            yaw_pitch[moving, 0] = np.arctan2(vectors[:, 2], vectors[:, 0])
            yaw_pitch[moving, 1] = np.arcsin(np.clip(vectors[:, 1], -1, 1))

    def _move_food(self) -> None:
        indexes = np.flatnonzero(self.food_active)
        if indexes.size == 0:
            return
        delta = self.config.delta_time
        noise = self.rng.normal(0, self.config.food.drift_strength, size=(indexes.size, 3))
        self.food_velocity[indexes] += noise.astype(np.float32) * math.sqrt(delta)
        self.food_velocity[indexes] *= math.exp(-self.config.food.drift_damping * delta)
        self.food_position[indexes] += self.food_velocity[indexes] * delta
        # Food has no orientation to realign.  Handling its cube collision in
        # place avoids allocating a capacity-sized dummy angle array and the
        # concatenate/unique work used by the fish reflection path.
        limit = self.config.world_size / 2 - self.config.food.radius
        positions = self.food_position[indexes]
        velocities = self.food_velocity[indexes]
        high = positions > limit
        low = positions < -limit
        if np.any(high):
            positions[high] = limit
            velocities[high] = -np.abs(velocities[high])
        if np.any(low):
            positions[low] = -limit
            velocities[low] = np.abs(velocities[low])
        self.food_position[indexes] = positions
        self.food_velocity[indexes] = velocities
        self.food_age[indexes] += delta
        for index in indexes[self.food_age[indexes] >= self.config.food.lifetime_seconds]:
            if self.config.ecology.enabled:
                self._deactivate_food(int(index))
            else:
                self._respawn_food(int(index))

    def _consume_food(self) -> None:
        prey = np.flatnonzero(self.prey_alive)
        food = np.flatnonzero(self.food_active)
        if prey.size == 0 or food.size == 0:
            return
        relative = self.prey_position[prey, None, :] - self.food_position[None, food, :]
        distance_squared = np.einsum("pfi,pfi->pf", relative, relative)
        contact = (
            self.config.fish.prey_radius * self.prey_radius_multiplier[prey]
            + self.config.food.radius
        )
        pairs = np.argwhere(distance_squared <= contact[:, None] ** 2)
        if pairs.size == 0:
            return
        order = np.argsort(distance_squared[pairs[:, 0], pairs[:, 1]])
        used_food: set[int] = set()
        for pair_index in order:
            prey_index = int(prey[pairs[pair_index, 0]])
            food_index = int(food[pairs[pair_index, 1]])
            if food_index in used_food:
                continue
            used_food.add(food_index)
            self.prey_energy[prey_index] = min(
                self.config.energy.maximum,
                self.prey_energy[prey_index] + self.config.energy.food_gain,
            )
            self.prey_rewards[prey_index] += self.config.rewards.food
            self.food_consumed += 1
            if self.config.ecology.enabled:
                self.prey_meal_reserve[prey_index] += 1
                self._deactivate_food(food_index)
            else:
                self._respawn_food(food_index)

    def _resolve_attacks(self, attack_actions: FloatArray) -> None:
        delta = self.config.delta_time
        self.predator_attack_cooldown = np.maximum(0, self.predator_attack_cooldown - delta).astype(
            np.float32
        )
        attackers = np.flatnonzero(
            self.predator_alive
            & (attack_actions > self.config.fish.attack_threshold)
            & (self.predator_attack_cooldown <= 0)
        )
        cone_cosine = math.cos(math.radians(self.config.fish.attack_cone_degrees / 2))
        for predator in attackers:
            predator = int(predator)
            self.predator_attack_cooldown[predator] = self.config.fish.attack_cooldown_seconds
            self.predator_energy[predator] -= self.config.energy.attack_cost
            prey = np.flatnonzero(self.prey_alive)
            if prey.size == 0:
                break
            relative = self.prey_position[prey] - self.predator_position[predator]
            distance = np.linalg.norm(relative, axis=1)
            direction = relative / np.maximum(distance[:, None], 1e-8)
            forward = self._forward(self.predator_yaw_pitch[predator : predator + 1])[0]
            capture_radius = (
                self.config.fish.attack_radius
                + self.config.fish.predator_radius
                * (self.predator_radius_multiplier[predator] - 1.0)
                + self.config.fish.prey_radius
                * (self.prey_radius_multiplier[prey] - 1.0)
            )
            valid = (distance <= capture_radius) & (
                direction @ forward >= cone_cosine
            )
            if not np.any(valid):
                self.predator_rewards[predator] += self.config.rewards.failed_attack
                self.failed_attacks += 1
                continue
            candidates = np.flatnonzero(valid)
            target = int(prey[candidates[np.argmin(distance[candidates])]])
            self.prey_alive[target] = False
            self.prey_rewards[target] += self.config.rewards.prey_death
            self.predator_rewards[predator] += self.config.rewards.predator_capture
            self.predator_energy[predator] = min(
                self.config.energy.maximum,
                self.predator_energy[predator] + self.config.energy.prey_capture_gain,
            )
            self.captures += 1
            if self.config.ecology.enabled:
                self.predator_capture_reserve[predator] += 1

    def _update_energy(
        self, prey_acceleration: FloatArray, predator_acceleration: FloatArray
    ) -> None:
        self._drain_energy(
            self.prey_alive,
            self.prey_velocity,
            prey_acceleration,
            self.prey_energy,
            self.prey_rewards,
            self.config.movement.prey_max_speed,
            self.config.movement.prey_acceleration,
            self.prey_max_speed_multiplier,
            self.config.rewards.prey_survival_per_second,
            self.config.rewards.prey_death,
        )
        self._drain_energy(
            self.predator_alive,
            self.predator_velocity,
            predator_acceleration,
            self.predator_energy,
            self.predator_rewards,
            self.config.movement.predator_max_speed,
            self.config.movement.predator_acceleration,
            self.predator_max_speed_multiplier,
            self.config.rewards.predator_survival_per_second,
            self.config.rewards.predator_death,
        )

    def _drain_energy(
        self,
        alive: BoolArray,
        velocity: FloatArray,
        acceleration: FloatArray,
        energy: FloatArray,
        rewards: FloatArray,
        max_speed: float,
        max_acceleration: float,
        speed_multiplier: FloatArray,
        survival_reward: float,
        death_reward: float,
    ) -> None:
        indexes = np.flatnonzero(alive)
        if indexes.size == 0:
            return
        effective_speed = max_speed * speed_multiplier[indexes]
        effective_acceleration = max_acceleration * speed_multiplier[indexes]
        speed_squared = (
            np.einsum("ij,ij->i", velocity[indexes], velocity[indexes])
            / effective_speed**2
        )
        acceleration_squared = (
            np.einsum("ij,ij->i", acceleration[indexes], acceleration[indexes])
            / effective_acceleration**2
        )
        energy[indexes] -= self.config.delta_time * (
            self.config.energy.baseline_cost
            + self.config.energy.velocity_squared_cost * speed_squared
            + self.config.energy.acceleration_squared_cost * acceleration_squared
        )
        rewards[indexes] += survival_reward * self.config.delta_time
        dead = indexes[energy[indexes] <= 0]
        if dead.size:
            energy[dead] = 0
            alive[dead] = False
            rewards[dead] += death_reward

    def _respawn_food(self, index: int) -> None:
        self.food_position[index] = self._sample_food_position()
        self.food_velocity[index] = self.rng.normal(0, 0.12, size=3)
        self.food_age[index] = 0
        self.food_active[index] = True

    def _deactivate_food(self, index: int) -> None:
        self.food_active[index] = False
        self.food_position[index] = 0
        self.food_velocity[index] = 0
        self.food_age[index] = 0

    def _spawn_food_over_time(self) -> None:
        """Fill vacant food slots at a fixed rate without banking saturation credit."""
        inactive = np.flatnonzero(~self.food_active)
        if inactive.size == 0:
            self.food_spawn_accumulator = 0.0
            return
        self.food_spawn_accumulator += (
            self.config.ecology.food_spawn_rate_per_second * self.config.delta_time
        )
        # Tiny tolerance makes rates deterministic at decimal step boundaries
        # (for example ten 0.1 credits must produce exactly one item).
        spawn_count = min(inactive.size, int(self.food_spawn_accumulator + 1e-9))
        if spawn_count == 0:
            return
        for index in inactive[:spawn_count]:
            self._respawn_food(int(index))
        self.food_spawn_accumulator = max(0.0, self.food_spawn_accumulator - spawn_count)
        if np.all(self.food_active):
            self.food_spawn_accumulator = 0.0

    def _reproduce(
        self,
        *,
        prey_eligible_vacancies: BoolArray | None = None,
        predator_eligible_vacancies: BoolArray | None = None,
    ) -> None:
        ecology = self.config.ecology
        if prey_eligible_vacancies is None:
            prey_eligible_vacancies = ~self.prey_alive
        if predator_eligible_vacancies is None:
            predator_eligible_vacancies = ~self.predator_alive
        self._reproduce_species(
            alive=self.prey_alive,
            position=self.prey_position,
            velocity=self.prey_velocity,
            yaw_pitch=self.prey_yaw_pitch,
            angular_velocity=self.prey_angular_velocity,
            energy=self.prey_energy,
            thrust=self.prey_thrust,
            last_actions=self.prey_last_actions,
            rewards=self.prey_rewards,
            reserve=self.prey_meal_reserve,
            threshold=ecology.prey_meals_per_offspring,
            parent_min_energy=ecology.prey_parent_min_energy,
            parent_energy_cost=ecology.prey_parent_energy_cost,
            offspring_energy=ecology.prey_offspring_energy_fraction * self.config.energy.maximum,
            radius=self.config.fish.prey_radius,
            speed_multiplier=self.prey_max_speed_multiplier,
            radius_multiplier=self.prey_radius_multiplier,
            vision_multiplier=self.prey_vision_range_multiplier,
            predator=False,
            eligible_vacancies=prey_eligible_vacancies,
        )
        if self.config.predator_enabled:
            self._reproduce_species(
                alive=self.predator_alive,
                position=self.predator_position,
                velocity=self.predator_velocity,
                yaw_pitch=self.predator_yaw_pitch,
                angular_velocity=self.predator_angular_velocity,
                energy=self.predator_energy,
                thrust=self.predator_thrust,
                last_actions=self.predator_last_actions,
                rewards=self.predator_rewards,
                reserve=self.predator_capture_reserve,
                threshold=ecology.predator_captures_per_offspring,
                parent_min_energy=ecology.predator_parent_min_energy,
                parent_energy_cost=ecology.predator_parent_energy_cost,
                offspring_energy=ecology.predator_offspring_energy_fraction
                * self.config.energy.maximum,
                radius=self.config.fish.predator_radius,
                speed_multiplier=self.predator_max_speed_multiplier,
                radius_multiplier=self.predator_radius_multiplier,
                vision_multiplier=self.predator_vision_range_multiplier,
                predator=True,
                eligible_vacancies=predator_eligible_vacancies,
            )

    def _reproduce_species(
        self,
        *,
        alive: BoolArray,
        position: FloatArray,
        velocity: FloatArray,
        yaw_pitch: FloatArray,
        angular_velocity: FloatArray,
        energy: FloatArray,
        thrust: FloatArray,
        last_actions: FloatArray,
        rewards: FloatArray,
        reserve: NDArray[np.int32],
        threshold: int,
        parent_min_energy: float,
        parent_energy_cost: float,
        offspring_energy: float,
        radius: float,
        speed_multiplier: FloatArray,
        radius_multiplier: FloatArray,
        vision_multiplier: FloatArray,
        predator: bool,
        eligible_vacancies: BoolArray,
    ) -> None:
        """Reproduce eligible parents into the first free stable slots."""
        parents = np.flatnonzero(alive).copy()
        for parent in parents:
            parent = int(parent)
            while reserve[parent] >= threshold and energy[parent] >= parent_min_energy:
                vacancies = np.flatnonzero(eligible_vacancies & ~alive)
                if vacancies.size == 0:
                    return
                child = int(vacancies[0])
                child_traits = self._offspring_traits(
                    np.asarray(
                        [
                            speed_multiplier[parent],
                            radius_multiplier[parent],
                            vision_multiplier[parent],
                        ],
                        dtype=np.float32,
                    )
                )
                speed_multiplier[child] = child_traits[0]
                radius_multiplier[child] = child_traits[1]
                vision_multiplier[child] = child_traits[2]
                limit = self.config.world_size / 2 - radius * radius_multiplier[child]
                position[child] = np.clip(
                    position[parent]
                    + self.rng.uniform(
                        -self.config.ecology.offspring_spawn_jitter,
                        self.config.ecology.offspring_spawn_jitter,
                        size=3,
                    ),
                    -limit,
                    limit,
                )
                velocity[child] = 0
                yaw_pitch[child, 0] = self.rng.uniform(-math.pi, math.pi)
                yaw_pitch[child, 1] = self.rng.uniform(-0.35, 0.35)
                angular_velocity[child] = 0
                energy[child] = offspring_energy
                thrust[child] = 0
                last_actions[child] = 0
                rewards[child] = 0
                reserve[child] = 0
                alive[child] = True
                energy[parent] -= parent_energy_cost
                reserve[parent] -= threshold
                if predator:
                    self.predator_attack_cooldown[child] = 0
                    self.predator_births += 1
                else:
                    self.prey_births += 1

    def _offspring_traits(self, parent_traits: FloatArray) -> FloatArray:
        """Inherit morphology, optionally adding seeded independent mutations."""
        ecology = self.config.ecology
        if not ecology.trait_mutation_enabled or ecology.trait_mutation_std == 0:
            return parent_traits.copy()
        mutated = parent_traits + self.rng.normal(
            0.0, ecology.trait_mutation_std, size=parent_traits.shape
        ).astype(np.float32)
        return np.clip(
            mutated,
            ecology.trait_multiplier_min,
            ecology.trait_multiplier_max,
        ).astype(np.float32)

    def _reset_inactive_traits(self) -> None:
        """Keep vacant stable slots neutral until a future birth claims them."""
        self.prey_max_speed_multiplier[~self.prey_alive] = 1
        self.prey_radius_multiplier[~self.prey_alive] = 1
        self.prey_vision_range_multiplier[~self.prey_alive] = 1
        self.predator_max_speed_multiplier[~self.predator_alive] = 1
        self.predator_radius_multiplier[~self.predator_alive] = 1
        self.predator_vision_range_multiplier[~self.predator_alive] = 1

    def _initialize_food_distribution(self) -> None:
        distribution = FoodDistribution(self.config.food.spatial_distribution)
        if distribution != FoodDistribution.CLUSTERED:
            self.food_cluster_centers = np.empty((0, 3), dtype=np.float32)
            return
        limit = self.config.world_size / 2 - self.config.food.radius
        self.food_cluster_centers = self.rng.uniform(
            -limit,
            limit,
            size=(self.config.food.cluster_count, 3),
        ).astype(np.float32)

    def _sample_food_position(self) -> FloatArray:
        """Sample one bounded position from the episode's configured distribution."""
        limit = self.config.world_size / 2 - self.config.food.radius
        distribution = FoodDistribution(self.config.food.spatial_distribution)
        if distribution == FoodDistribution.UNIFORM:
            return self.rng.uniform(-limit, limit, size=3).astype(np.float32)
        if distribution == FoodDistribution.CLUSTERED:
            center = self.food_cluster_centers[
                int(self.rng.integers(0, len(self.food_cluster_centers)))
            ]
            spread = self.config.world_size * self.config.food.cluster_spread_fraction
            return np.clip(
                center + self.rng.normal(0, spread, size=3),
                -limit,
                limit,
            ).astype(np.float32)

        # Raising U to a power greater than one concentrates samples near the
        # lower boundary while retaining support throughout the full water column.
        horizontal = self.rng.uniform(-limit, limit, size=2)
        depth_fraction = self.rng.random() ** self.config.food.depth_bias_exponent
        return np.asarray(
            [horizontal[0], -limit + 2 * limit * depth_fraction, horizontal[1]],
            dtype=np.float32,
        )

    def _encode_all_observations(self) -> None:
        self.prey_observations.fill(0)
        self.predator_observations.fill(0)
        candidates = (
            np.flatnonzero(self.food_active),
            np.flatnonzero(self.prey_alive),
            np.flatnonzero(self.predator_alive),
        )
        self._encode_species_observations(
            EntityKind.PREY, candidates[1], self.prey_observations, candidates
        )
        self._encode_species_observations(
            EntityKind.PREDATOR, candidates[2], self.predator_observations, candidates
        )
        noise = self.config.sensors.observation_noise_std
        if noise > 0:
            self._add_observation_noise(self.prey_observations, self.prey_alive, noise)
            self._add_observation_noise(self.predator_observations, self.predator_alive, noise)

    def _encode_species_observations(
        self,
        observer_kind: EntityKind,
        observer_indexes: NDArray[np.intp],
        output: FloatArray,
        candidate_indexes: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]],
    ) -> None:
        """Encode every living member of one species as a single NumPy batch.

        Per-agent Python dispatch dominated large-population rollouts.  Keeping
        observers on one axis and candidates on another preserves the same
        fixed observation layout while moving cone tests and feature creation
        into contiguous array operations.
        """
        count = observer_indexes.size
        if count == 0:
            return
        if observer_kind == EntityKind.PREY:
            positions = self.prey_position[observer_indexes]
            velocities = self.prey_velocity[observer_indexes]
            angles = self.prey_yaw_pitch[observer_indexes]
            angular = self.prey_angular_velocity[observer_indexes]
            energy = self.prey_energy[observer_indexes]
            thrust = self.prey_thrust[observer_indexes]
            cooldown = np.zeros(count, dtype=np.float32)
            max_speed = (
                self.config.movement.prey_max_speed
                * self.prey_max_speed_multiplier[observer_indexes]
            )
            turn_rate = self.config.movement.prey_turn_rate
            radius = self.config.fish.prey_radius * self.prey_radius_multiplier[observer_indexes]
            vision_range = (
                self.config.sensors.prey_vision_distance
                * self.prey_vision_range_multiplier[observer_indexes]
            )
        else:
            positions = self.predator_position[observer_indexes]
            velocities = self.predator_velocity[observer_indexes]
            angles = self.predator_yaw_pitch[observer_indexes]
            angular = self.predator_angular_velocity[observer_indexes]
            energy = self.predator_energy[observer_indexes]
            thrust = self.predator_thrust[observer_indexes]
            cooldown = self.predator_attack_cooldown[observer_indexes]
            max_speed = (
                self.config.movement.predator_max_speed
                * self.predator_max_speed_multiplier[observer_indexes]
            )
            turn_rate = self.config.movement.predator_turn_rate
            radius = (
                self.config.fish.predator_radius
                * self.predator_radius_multiplier[observer_indexes]
            )
            vision_range = (
                self.config.sensors.predator_vision_distance
                * self.predator_vision_range_multiplier[observer_indexes]
            )

        # Use the scalar basis routine here to retain its float32 rounding.  At
        # most 160 tiny calls are inexpensive; the O(observers*candidates)
        # category work below is the part that benefits from batching.
        forward = np.empty((count, 3), dtype=np.float32)
        right = np.empty_like(forward)
        up = np.empty_like(forward)
        for row, angle in enumerate(angles):
            forward[row], right[row], up[row] = self._basis(angle)

        encoded = np.zeros((count, self.observation_size), dtype=np.float32)
        encoded[:, 0] = np.einsum("ij,ij->i", velocities, right) / max_speed
        encoded[:, 1] = np.einsum("ij,ij->i", velocities, up) / max_speed
        encoded[:, 2] = np.einsum("ij,ij->i", velocities, forward) / max_speed
        encoded[:, 3:5] = angular / turn_rate
        encoded[:, 5] = energy / self.config.energy.maximum
        encoded[:, 6] = max_speed / max(
            self.config.movement.prey_max_speed,
            self.config.movement.predator_max_speed,
        )
        encoded[:, 7] = thrust
        encoded[:, 8] = cooldown / self.config.fish.attack_cooldown_seconds
        for row in range(count):
            directions = (right[row], -right[row], up[row], -up[row], forward[row], -forward[row])
            encoded[row, 9:15] = (
                np.asarray(
                    [
                        self._distance_to_boundary(positions[row], direction, radius[row])
                        for direction in directions
                    ],
                    dtype=np.float32,
                )
                / self.config.world_size
            )

        cursor = SELF_FEATURE_SIZE
        categories = (
            (EntityKind.FOOD, self.config.sensors.food_slots, candidate_indexes[0]),
            (EntityKind.PREY, self.config.sensors.prey_slots, candidate_indexes[1]),
            (EntityKind.PREDATOR, self.config.sensors.predator_slots, candidate_indexes[2]),
        )
        for kind, slots, indexes in categories:
            self._encode_entity_category_batch(
                encoded[:, cursor : cursor + slots * ENTITY_FEATURE_SIZE],
                slots,
                indexes,
                observer_kind,
                observer_indexes,
                radius,
                positions,
                velocities,
                forward,
                right,
                up,
                vision_range,
                kind,
            )
            cursor += slots * ENTITY_FEATURE_SIZE
        output[observer_indexes] = encoded

    def _encode_entity_category_batch(
        self,
        destination: FloatArray,
        slots: int,
        indexes: NDArray[np.intp],
        observer_kind: EntityKind,
        observer_indexes: NDArray[np.intp],
        observer_radius: FloatArray,
        observer_positions: FloatArray,
        observer_velocities: FloatArray,
        forward: FloatArray,
        right: FloatArray,
        up: FloatArray,
        vision_range: FloatArray,
        kind: EntityKind,
    ) -> None:
        if slots == 0 or indexes.size == 0:
            return
        positions, velocities, _, candidate_radii = self._entity_arrays(kind)
        relative = positions[indexes][None, :, :] - observer_positions[:, None, :]
        distance = np.sqrt(np.einsum("ocj,ocj->oc", relative, relative))
        local_right = np.einsum("ocj,oj->oc", relative, right)
        local_up = np.einsum("ocj,oj->oc", relative, up)
        local_forward = np.einsum("ocj,oj->oc", relative, forward)
        bearing = np.arctan2(local_right, local_forward)
        elevation = np.arctan2(local_up, np.sqrt(local_right**2 + local_forward**2))
        sensors = self.config.sensors
        visible = (distance <= sensors.proximity_radius) | (
            (distance <= vision_range[:, None])
            & (local_forward > 0)
            & (np.abs(bearing) <= math.radians(sensors.horizontal_fov_degrees / 2))
            & (np.abs(elevation) <= math.radians(sensors.vertical_fov_degrees / 2))
        )
        if kind == observer_kind:
            visible &= observer_indexes[:, None] != indexes[None, :]

        selected_count = min(slots, indexes.size)
        masked_distance = np.where(visible, distance, np.inf)
        selected = np.argsort(masked_distance, axis=1)[:, :selected_count]
        selected_visible = np.take_along_axis(visible, selected, axis=1)
        selected_distance = np.take_along_axis(distance, selected, axis=1)
        selected_right = np.take_along_axis(local_right, selected, axis=1)
        selected_up = np.take_along_axis(local_up, selected, axis=1)
        selected_forward = np.take_along_axis(local_forward, selected, axis=1)
        selected_bearing = np.take_along_axis(bearing, selected, axis=1)
        selected_elevation = np.take_along_axis(elevation, selected, axis=1)

        features = destination.reshape(destination.shape[0], slots, ENTITY_FEATURE_SIZE)
        chosen = features[:, :selected_count]
        chosen[:, :, 0] = selected_right / vision_range[:, None]
        chosen[:, :, 1] = selected_up / vision_range[:, None]
        chosen[:, :, 2] = selected_forward / vision_range[:, None]
        selected_velocity = velocities[indexes[selected]] - observer_velocities[:, None, :]
        maximum_speed = max(
            self.config.movement.prey_max_speed,
            self.config.movement.predator_max_speed,
        )
        chosen[:, :, 3] = np.einsum("okj,oj->ok", selected_velocity, right) / maximum_speed
        chosen[:, :, 4] = np.einsum("okj,oj->ok", selected_velocity, up) / maximum_speed
        chosen[:, :, 5] = np.einsum("okj,oj->ok", selected_velocity, forward) / maximum_speed
        chosen[:, :, 6] = selected_distance / vision_range[:, None]
        chosen[:, :, 7] = selected_bearing / math.pi
        chosen[:, :, 8] = selected_elevation / (math.pi / 2)
        chosen[:, :, 9 + int(kind)] = 1
        if np.isscalar(candidate_radii):
            selected_radii = np.full_like(selected_distance, candidate_radii)
        else:
            selected_radii = candidate_radii[indexes][selected]
        chosen[:, :, 12] = selected_radii / observer_radius[:, None]
        if observer_kind == EntityKind.PREDATOR:
            forward_fraction = np.divide(
                selected_forward,
                selected_distance,
                out=np.zeros_like(selected_distance),
                where=selected_distance > 0,
            )
            attack_cosine = math.cos(math.radians(self.config.fish.attack_cone_degrees / 2))
            capture_radius = (
                self.config.fish.attack_radius
                + observer_radius[:, None]
                - self.config.fish.predator_radius
                + selected_radii
                - self._base_radius(kind)
            )
            chosen[:, :, 13] = (
                (selected_distance <= capture_radius)
                & (selected_distance > 0)
                & (forward_fraction >= attack_cosine)
            )
        chosen[:, :, 14] = selected_distance <= sensors.proximity_radius
        chosen[:, :, 15] = 1
        chosen *= selected_visible[:, :, None]

    def _add_observation_noise(
        self, observations: FloatArray, alive: BoolArray, standard_deviation: float
    ) -> None:
        """Noise continuous values while preserving padding, types, flags, and masks."""
        continuous = np.zeros(self.observation_size, dtype=np.bool_)
        continuous[:SELF_FEATURE_SIZE] = True
        slot_count = (
            self.config.sensors.food_slots
            + self.config.sensors.prey_slots
            + self.config.sensors.predator_slots
        )
        for slot in range(slot_count):
            start = SELF_FEATURE_SIZE + slot * ENTITY_FEATURE_SIZE
            continuous[start : start + 9] = True
            continuous[start + 12] = True
        for entity in np.flatnonzero(alive):
            noise = self.rng.normal(0, standard_deviation, size=self.observation_size)
            entity_slots = observations[entity, SELF_FEATURE_SIZE:].reshape(
                slot_count, ENTITY_FEATURE_SIZE
            )
            visible = np.repeat(entity_slots[:, 15] == 1, ENTITY_FEATURE_SIZE)
            enabled = continuous.copy()
            enabled[SELF_FEATURE_SIZE:] &= visible
            observations[entity, enabled] += noise[enabled].astype(np.float32)

    def _observation(self, observer_kind: EntityKind, observer: int) -> FloatArray:
        output = np.zeros(self.observation_size, dtype=np.float32)
        candidates = (
            np.flatnonzero(self.food_active),
            np.flatnonzero(self.prey_alive),
            np.flatnonzero(self.predator_alive),
        )
        self._encode_observation_into(observer_kind, observer, output, candidates)
        return output

    def _encode_observation_into(
        self,
        observer_kind: EntityKind,
        observer: int,
        output: FloatArray,
        candidate_indexes: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]],
    ) -> None:
        """Encode one observation into reusable storage.

        Candidate discovery and entity feature construction are vectorized per
        category.  This is the hot path during rollout collection, so it avoids
        one Python call and several temporary arrays for every visible slot.
        """
        if observer_kind == EntityKind.PREY:
            position = self.prey_position[observer]
            velocity = self.prey_velocity[observer]
            angles = self.prey_yaw_pitch[observer]
            angular = self.prey_angular_velocity[observer]
            energy = self.prey_energy[observer]
            thrust = self.prey_thrust[observer]
            max_speed = (
                self.config.movement.prey_max_speed
                * self.prey_max_speed_multiplier[observer]
            )
            radius = self.config.fish.prey_radius * self.prey_radius_multiplier[observer]
            vision_range = (
                self.config.sensors.prey_vision_distance
                * self.prey_vision_range_multiplier[observer]
            )
            cooldown = 0.0
        else:
            position = self.predator_position[observer]
            velocity = self.predator_velocity[observer]
            angles = self.predator_yaw_pitch[observer]
            angular = self.predator_angular_velocity[observer]
            energy = self.predator_energy[observer]
            thrust = self.predator_thrust[observer]
            max_speed = (
                self.config.movement.predator_max_speed
                * self.predator_max_speed_multiplier[observer]
            )
            radius = (
                self.config.fish.predator_radius
                * self.predator_radius_multiplier[observer]
            )
            vision_range = (
                self.config.sensors.predator_vision_distance
                * self.predator_vision_range_multiplier[observer]
            )
            cooldown = self.predator_attack_cooldown[observer]

        forward, right, up = self._basis(angles)
        output[0:3] = self._to_local(velocity, forward, right, up) / max_speed
        own_turn_rate = (
            self.config.movement.prey_turn_rate
            if observer_kind == EntityKind.PREY
            else self.config.movement.predator_turn_rate
        )
        output[3:5] = angular / own_turn_rate
        output[5] = energy / self.config.energy.maximum
        output[6] = max_speed / max(
            self.config.movement.prey_max_speed, self.config.movement.predator_max_speed
        )
        output[7] = thrust
        output[8] = cooldown / self.config.fish.attack_cooldown_seconds
        output[9:15] = (
            np.array(
                [
                    self._distance_to_boundary(position, right, radius),
                    self._distance_to_boundary(position, -right, radius),
                    self._distance_to_boundary(position, up, radius),
                    self._distance_to_boundary(position, -up, radius),
                    self._distance_to_boundary(position, forward, radius),
                    self._distance_to_boundary(position, -forward, radius),
                ],
                dtype=np.float32,
            )
            / self.config.world_size
        )

        cursor = SELF_FEATURE_SIZE
        categories = (
            (EntityKind.FOOD, self.config.sensors.food_slots, candidate_indexes[0]),
            (EntityKind.PREY, self.config.sensors.prey_slots, candidate_indexes[1]),
            (
                EntityKind.PREDATOR,
                self.config.sensors.predator_slots,
                candidate_indexes[2],
            ),
        )
        for kind, slots, indexes in categories:
            self._encode_entity_category(
                output[cursor : cursor + slots * ENTITY_FEATURE_SIZE],
                slots,
                indexes,
                observer_kind,
                observer,
                radius,
                position,
                velocity,
                forward,
                right,
                up,
                vision_range,
                kind,
            )
            cursor += slots * ENTITY_FEATURE_SIZE

    def _encode_entity_category(
        self,
        destination: FloatArray,
        slots: int,
        indexes: NDArray[np.intp],
        observer_kind: EntityKind,
        observer: int,
        observer_radius: float,
        observer_position: FloatArray,
        observer_velocity: FloatArray,
        forward: FloatArray,
        right: FloatArray,
        up: FloatArray,
        vision_range: float,
        kind: EntityKind,
    ) -> None:
        if slots == 0 or indexes.size == 0:
            return
        if kind == observer_kind:
            indexes = indexes[indexes != observer]
            if indexes.size == 0:
                return

        positions, velocities, _, candidate_radii = self._entity_arrays(kind)
        relative = positions[indexes] - observer_position
        distance_squared = np.einsum("ij,ij->i", relative, relative)
        distance = np.sqrt(distance_squared)
        local_right = relative @ right
        local_up = relative @ up
        local_forward = relative @ forward
        bearing = np.arctan2(local_right, local_forward)
        elevation = np.arctan2(local_up, np.sqrt(local_right**2 + local_forward**2))
        sensors = self.config.sensors
        visible = (distance <= sensors.proximity_radius) | (
            (distance <= vision_range)
            & (local_forward > 0)
            & (np.abs(bearing) <= math.radians(sensors.horizontal_fov_degrees / 2))
            & (np.abs(elevation) <= math.radians(sensors.vertical_fov_degrees / 2))
        )
        visible_rows = np.flatnonzero(visible)
        if visible_rows.size == 0:
            return
        order = np.argsort(distance[visible_rows])[:slots]
        rows = visible_rows[order]
        count = rows.size
        features = destination.reshape(slots, ENTITY_FEATURE_SIZE)[:count]

        features[:, 0] = local_right[rows] / vision_range
        features[:, 1] = local_up[rows] / vision_range
        features[:, 2] = local_forward[rows] / vision_range
        relative_velocity = velocities[indexes[rows]] - observer_velocity
        maximum_speed = max(
            self.config.movement.prey_max_speed,
            self.config.movement.predator_max_speed,
        )
        features[:, 3] = (relative_velocity @ right) / maximum_speed
        features[:, 4] = (relative_velocity @ up) / maximum_speed
        features[:, 5] = (relative_velocity @ forward) / maximum_speed
        selected_distance = distance[rows]
        features[:, 6] = selected_distance / vision_range
        features[:, 7] = bearing[rows] / math.pi
        features[:, 8] = elevation[rows] / (math.pi / 2)
        features[:, 9 + int(kind)] = 1
        if np.isscalar(candidate_radii):
            selected_radii = np.full(count, candidate_radii, dtype=np.float32)
        else:
            selected_radii = candidate_radii[indexes[rows]]
        features[:, 12] = selected_radii / observer_radius
        attack_cosine = math.cos(math.radians(self.config.fish.attack_cone_degrees / 2))
        if observer_kind == EntityKind.PREDATOR:
            forward_fraction = np.divide(
                local_forward[rows],
                selected_distance,
                out=np.zeros_like(selected_distance),
                where=selected_distance > 0,
            )
            capture_radius = (
                self.config.fish.attack_radius
                + observer_radius
                - self.config.fish.predator_radius
                + selected_radii
                - self._base_radius(kind)
            )
            features[:, 13] = (
                (selected_distance <= capture_radius)
                & (selected_distance > 0)
                & (forward_fraction >= attack_cosine)
            )
        features[:, 14] = selected_distance <= sensors.proximity_radius
        features[:, 15] = 1

    def _visible_entities(
        self,
        observer_kind: EntityKind,
        observer: int,
        position: FloatArray,
        velocity: FloatArray,
        forward: FloatArray,
        right: FloatArray,
        up: FloatArray,
        vision_range: float,
        kind: EntityKind,
    ) -> list[int]:
        del velocity
        candidate_position, _, active, _ = self._entity_arrays(kind)
        indexes = np.flatnonzero(active)
        if kind == observer_kind:
            indexes = indexes[indexes != observer]
        if indexes.size == 0:
            return []
        relative = candidate_position[indexes] - position
        distance = np.linalg.norm(relative, axis=1)
        local_right = relative @ right
        local_up = relative @ up
        local_forward = relative @ forward
        bearing = np.arctan2(local_right, local_forward)
        elevation = np.arctan2(local_up, np.sqrt(local_right**2 + local_forward**2))
        proximity = distance <= self.config.sensors.proximity_radius
        in_cone = (
            (distance <= vision_range)
            & (local_forward > 0)
            & (np.abs(bearing) <= math.radians(self.config.sensors.horizontal_fov_degrees / 2))
            & (np.abs(elevation) <= math.radians(self.config.sensors.vertical_fov_degrees / 2))
        )
        indexes = indexes[proximity | in_cone]
        if indexes.size == 0:
            return []
        distances = np.linalg.norm(candidate_position[indexes] - position, axis=1)
        return [int(value) for value in indexes[np.argsort(distances)]]

    def _entity_features(
        self,
        observer_kind: EntityKind,
        observer_radius: float,
        observer_position: FloatArray,
        observer_velocity: FloatArray,
        forward: FloatArray,
        right: FloatArray,
        up: FloatArray,
        vision_range: float,
        kind: EntityKind,
        index: int,
    ) -> FloatArray:
        positions, velocities, _, candidate_radii = self._entity_arrays(kind)
        candidate_radius = (
            candidate_radii if np.isscalar(candidate_radii) else candidate_radii[index]
        )
        relative = positions[index] - observer_position
        relative_velocity = velocities[index] - observer_velocity
        local = self._to_local(relative, forward, right, up)
        local_velocity = self._to_local(relative_velocity, forward, right, up)
        distance = float(np.linalg.norm(relative))
        bearing = math.atan2(float(local[0]), float(local[2]))
        elevation = math.atan2(float(local[1]), math.hypot(float(local[0]), float(local[2])))
        feature = np.zeros(ENTITY_FEATURE_SIZE, dtype=np.float32)
        feature[0:3] = local / vision_range
        feature[3:6] = local_velocity / max(
            self.config.movement.prey_max_speed, self.config.movement.predator_max_speed
        )
        feature[6] = distance / vision_range
        feature[7] = bearing / math.pi
        feature[8] = elevation / (math.pi / 2)
        feature[9 + int(kind)] = 1
        feature[12] = candidate_radius / observer_radius
        attack_cosine = math.cos(math.radians(self.config.fish.attack_cone_degrees / 2))
        feature[13] = float(
            observer_kind == EntityKind.PREDATOR
            and distance
            <= self.config.fish.attack_radius
            + observer_radius
            - self.config.fish.predator_radius
            + candidate_radius
            - self._base_radius(kind)
            and distance > 0
            and local[2] / distance >= attack_cosine
        )
        feature[14] = float(distance <= self.config.sensors.proximity_radius)
        feature[15] = 1
        return feature

    def _entity_arrays(
        self, kind: EntityKind
    ) -> tuple[FloatArray, FloatArray, BoolArray, float | FloatArray]:
        if kind == EntityKind.FOOD:
            return self.food_position, self.food_velocity, self.food_active, self.config.food.radius
        if kind == EntityKind.PREY:
            return (
                self.prey_position,
                self.prey_velocity,
                self.prey_alive,
                self.config.fish.prey_radius * self.prey_radius_multiplier,
            )
        return (
            self.predator_position,
            self.predator_velocity,
            self.predator_alive,
            self.config.fish.predator_radius * self.predator_radius_multiplier,
        )

    def _base_radius(self, kind: EntityKind) -> float:
        if kind == EntityKind.FOOD:
            return self.config.food.radius
        if kind == EntityKind.PREY:
            return self.config.fish.prey_radius
        return self.config.fish.predator_radius

    @staticmethod
    def _forward(yaw_pitch: FloatArray) -> FloatArray:
        yaw = yaw_pitch[:, 0]
        pitch = yaw_pitch[:, 1]
        cosine = np.cos(pitch)
        return np.stack((cosine * np.cos(yaw), np.sin(pitch), cosine * np.sin(yaw)), axis=1).astype(
            np.float32
        )

    @staticmethod
    def _basis(angles: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        yaw, pitch = float(angles[0]), float(angles[1])
        sine_yaw = math.sin(yaw)
        cosine_yaw = math.cos(yaw)
        sine_pitch = math.sin(pitch)
        cosine_pitch = math.cos(pitch)
        forward = np.array(
            [cosine_pitch * cosine_yaw, sine_pitch, cosine_pitch * sine_yaw],
            dtype=np.float32,
        )
        right = np.array([-sine_yaw, 0, cosine_yaw], dtype=np.float32)
        # Analytic cross(right, forward), avoiding NumPy's generalized
        # cross-product machinery for these fixed three-element vectors.
        up = np.array(
            [-cosine_yaw * sine_pitch, cosine_pitch, -sine_yaw * sine_pitch],
            dtype=np.float32,
        )
        return forward, right, up

    def _distance_to_boundary(
        self, position: FloatArray, direction: FloatArray, radius: float
    ) -> float:
        limit = self.config.world_size / 2 - radius
        distances: list[float] = []
        for axis in range(3):
            component = float(direction[axis])
            if component > 1e-8:
                distances.append((limit - float(position[axis])) / component)
            elif component < -1e-8:
                distances.append((-limit - float(position[axis])) / component)
        return max(0.0, min(distances)) if distances else self.config.world_size

    @staticmethod
    def _to_local(
        vector: FloatArray, forward: FloatArray, right: FloatArray, up: FloatArray
    ) -> FloatArray:
        return np.array([vector @ right, vector @ up, vector @ forward], dtype=np.float32)

    def _result(
        self,
        *,
        terminated: bool,
        truncated: bool,
        prey_died: BoolArray | None = None,
        predator_died: BoolArray | None = None,
    ) -> StepResult:
        if prey_died is None:
            prey_died = np.zeros_like(self.prey_alive)
        if predator_died is None:
            predator_died = np.zeros_like(self.predator_alive)
        return StepResult(
            prey_observations=self.prey_observations.copy(),
            predator_observations=self.predator_observations.copy(),
            prey_rewards=self.prey_rewards.copy(),
            predator_rewards=self.predator_rewards.copy(),
            prey_alive=self.prey_alive.copy(),
            predator_alive=self.predator_alive.copy(),
            prey_died=prey_died.copy(),
            predator_died=predator_died.copy(),
            terminated=terminated,
            truncated=truncated,
            info=self._info(),
        )

    def _info(self) -> dict[str, int | float | str]:
        return {
            "stage": self.config.stage.value,
            "step": self.step_count,
            "food_consumed": self.food_consumed,
            "captures": self.captures,
            "failed_attacks": self.failed_attacks,
            "prey_births": self.prey_births,
            "predator_births": self.predator_births,
            "food_active": int(np.count_nonzero(self.food_active)),
            "prey_alive": int(np.count_nonzero(self.prey_alive)),
            "predators_alive": int(np.count_nonzero(self.predator_alive)),
        }

    def viewer_frame(self, selected_agent: tuple[str, int] | None = None) -> dict[str, object]:
        """Return a renderer-safe snapshot; mutating it cannot mutate the environment."""
        frame: dict[str, object] = {
            "protocol": 1,
            "step": self.step_count,
            "world_size": self.config.world_size,
            "prey": self._frame_entities(
                self.prey_position,
                self.prey_velocity,
                self.prey_energy,
                self.prey_alive,
                self.prey_max_speed_multiplier,
                self.prey_radius_multiplier,
                self.prey_vision_range_multiplier,
            ),
            "predators": self._frame_entities(
                self.predator_position,
                self.predator_velocity,
                self.predator_energy,
                self.predator_alive,
                self.predator_max_speed_multiplier,
                self.predator_radius_multiplier,
                self.predator_vision_range_multiplier,
            ),
            "food": {
                "position": self.food_position[self.food_active].copy().tolist(),
                "velocity": self.food_velocity[self.food_active].copy().tolist(),
            },
            "metrics": self._info(),
        }
        if selected_agent is not None:
            frame["inspection"] = self.inspect_agent(*selected_agent)
        return frame

    def inspect_agent(self, entity_type: str, agent_id: int) -> dict[str, object] | None:
        """Return debug state for a stable fish slot without exposing mutable arrays."""
        if entity_type == "prey":
            capacity = self.config.population.max_prey
            if not 0 <= agent_id < capacity:
                return None
            return {
                "type": entity_type,
                "id": agent_id,
                "dense_index": agent_id,
                "alive": bool(self.prey_alive[agent_id]),
                "position": self.prey_position[agent_id].copy().tolist(),
                "velocity": self.prey_velocity[agent_id].copy().tolist(),
                "energy": float(self.prey_energy[agent_id]),
                "observation": self.prey_observations[agent_id].copy().tolist(),
                "last_action": self.prey_last_actions[agent_id].copy().tolist(),
                "reward": float(self.prey_rewards[agent_id]),
                "attack_cooldown": 0.0,
                "traits": self._agent_traits("prey", agent_id),
                "recurrent_state": None,
            }
        if entity_type == "predator":
            capacity = self.config.population.max_predators
            if not 0 <= agent_id < capacity:
                return None
            return {
                "type": entity_type,
                "id": agent_id,
                "dense_index": agent_id,
                "alive": bool(self.predator_alive[agent_id]),
                "position": self.predator_position[agent_id].copy().tolist(),
                "velocity": self.predator_velocity[agent_id].copy().tolist(),
                "energy": float(self.predator_energy[agent_id]),
                "observation": self.predator_observations[agent_id].copy().tolist(),
                "last_action": self.predator_last_actions[agent_id].copy().tolist(),
                "reward": float(self.predator_rewards[agent_id]),
                "attack_cooldown": float(self.predator_attack_cooldown[agent_id]),
                "traits": self._agent_traits("predator", agent_id),
                "recurrent_state": None,
            }
        return None

    @staticmethod
    def _frame_entities(
        position: FloatArray,
        velocity: FloatArray,
        energy: FloatArray,
        alive: BoolArray,
        speed_multiplier: FloatArray,
        radius_multiplier: FloatArray,
        vision_multiplier: FloatArray,
    ) -> dict[str, object]:
        return {
            "id": np.flatnonzero(alive).tolist(),
            "position": position[alive].copy().tolist(),
            "velocity": velocity[alive].copy().tolist(),
            "energy": energy[alive].copy().tolist(),
            "max_speed_multiplier": speed_multiplier[alive].copy().tolist(),
            "radius_multiplier": radius_multiplier[alive].copy().tolist(),
            "vision_range_multiplier": vision_multiplier[alive].copy().tolist(),
        }

    def _agent_traits(self, entity_type: str, agent_id: int) -> dict[str, float]:
        if entity_type == "prey":
            arrays = (
                self.prey_max_speed_multiplier,
                self.prey_radius_multiplier,
                self.prey_vision_range_multiplier,
            )
        else:
            arrays = (
                self.predator_max_speed_multiplier,
                self.predator_radius_multiplier,
                self.predator_vision_range_multiplier,
            )
        return {
            "max_speed_multiplier": float(arrays[0][agent_id]),
            "radius_multiplier": float(arrays[1][agent_id]),
            "vision_range_multiplier": float(arrays[2][agent_id]),
        }

    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)
