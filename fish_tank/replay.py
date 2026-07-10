"""Versioned, deterministic trajectory recording and replay.

The on-disk format is a compressed NumPy archive containing only numeric
arrays and UTF-8 byte buffers.  It deliberately never relies on pickle.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
from numpy.typing import NDArray

from .config import (
    CurriculumStage,
    EcologyConfig,
    EnergyConfig,
    EnvironmentConfig,
    FishConfig,
    FoodConfig,
    MovementConfig,
    PopulationConfig,
    RewardConfig,
    SensorConfig,
)
from .environment import FishTankEnvironment
from .schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE, StepResult

FORMAT_VERSION = 1
VIEWER_PROTOCOL = 1

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


class ReplayFormatError(ValueError):
    """Raised when an archive is unsupported, incomplete, or inconsistent."""


class ReplayMismatchError(AssertionError):
    """Raised when recorded actions do not reproduce recorded outcomes."""


def _utf8(value: object) -> NDArray[np.uint8]:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return np.frombuffer(encoded, dtype=np.uint8).copy()


def _decode_utf8(value: NDArray[np.generic]) -> object:
    if value.dtype != np.uint8 or value.ndim != 1:
        raise ReplayFormatError("JSON fields must be one-dimensional uint8 arrays")
    try:
        return json.loads(value.tobytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReplayFormatError("invalid UTF-8 JSON field") from error


def _config_from_dict(raw: Mapping[str, object]) -> EnvironmentConfig:
    """Reconstruct a config without accepting executable or pickled objects."""
    try:
        return EnvironmentConfig(
            world_size=float(raw["world_size"]),
            physics_hz=int(raw["physics_hz"]),
            episode_seconds=float(raw["episode_seconds"]),
            seed=int(raw["seed"]),
            stage=CurriculumStage(str(raw["stage"])),
            population=PopulationConfig(**raw["population"]),  # type: ignore[arg-type]
            sensors=SensorConfig(**raw["sensors"]),  # type: ignore[arg-type]
            movement=MovementConfig(**raw["movement"]),  # type: ignore[arg-type]
            energy=EnergyConfig(**raw["energy"]),  # type: ignore[arg-type]
            food=FoodConfig(**raw["food"]),  # type: ignore[arg-type]
            ecology=EcologyConfig(**raw.get("ecology", {})),  # type: ignore[arg-type]
            fish=FishConfig(**raw["fish"]),  # type: ignore[arg-type]
            rewards=RewardConfig(**raw["rewards"]),  # type: ignore[arg-type]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ReplayFormatError("invalid environment config metadata") from error


def _stack(items: list[NDArray[np.generic]], shape: tuple[int, ...], dtype: np.dtype) -> NDArray:
    if not items:
        return np.empty((0, *shape), dtype=dtype)
    return np.stack(items).astype(dtype, copy=False)


def _pack_ragged(
    frames: list[dict[str, object]], group: str, fields: tuple[str, ...]
) -> dict[str, NDArray]:
    offsets = np.zeros(len(frames) + 1, dtype=np.int64)
    packed: dict[str, list[NDArray[np.float32]]] = {field: [] for field in fields}
    for index, frame in enumerate(frames):
        entity_group = frame[group]
        if not isinstance(entity_group, dict):
            raise ReplayFormatError(f"invalid viewer frame group: {group}")
        count = len(entity_group[fields[0]])  # type: ignore[arg-type]
        offsets[index + 1] = offsets[index] + count
        for field in fields:
            width = 1 if field in {
                "energy",
                "max_speed_multiplier",
                "radius_multiplier",
                "vision_range_multiplier",
            } else 3
            array = np.asarray(entity_group[field], dtype=np.float32)
            array = array.reshape(count, width)
            packed[field].append(array)
    result: dict[str, NDArray] = {f"frame_{group}_offsets": offsets}
    for field, chunks in packed.items():
        width = 1 if field in {
            "energy",
            "max_speed_multiplier",
            "radius_multiplier",
            "vision_range_multiplier",
        } else 3
        result[f"frame_{group}_{field}"] = (
            np.concatenate(chunks, axis=0) if chunks else np.empty((0, width), dtype=np.float32)
        )
    return result


class TrajectoryRecorder:
    """Own an environment episode and record every transition and viewer frame."""

    def __init__(
        self,
        environment: FishTankEnvironment,
        *,
        seed: int | None = None,
        policy_name: str | None = None,
    ):
        self.environment = environment
        self.seed = environment.config.seed if seed is None else seed
        self.policy_name = policy_name
        self.initial_result = environment.reset(seed=self.seed)
        self._frames = [environment.viewer_frame()]
        self._prey_actions: list[FloatArray] = []
        self._predator_actions: list[FloatArray] = []
        self._prey_rewards: list[FloatArray] = []
        self._predator_rewards: list[FloatArray] = []
        self._prey_alive: list[BoolArray] = [self.initial_result.prey_alive]
        self._predator_alive: list[BoolArray] = [self.initial_result.predator_alive]
        self._food_active: list[BoolArray] = [environment.food_active.copy()]
        self._prey_meal_reserve = [environment.prey_meal_reserve.copy()]
        self._predator_capture_reserve = [environment.predator_capture_reserve.copy()]
        self._food_spawn_accumulator = [environment.food_spawn_accumulator]
        self._prey_died: list[BoolArray] = []
        self._predator_died: list[BoolArray] = []
        self._terminated: list[bool] = []
        self._truncated: list[bool] = []
        self._episode_finished = False

    @property
    def step_count(self) -> int:
        return len(self._prey_actions)

    def step(
        self, prey_actions: FloatArray, predator_actions: FloatArray | None = None
    ) -> StepResult:
        """Advance and record one transition, returning the normal environment result."""
        if self._episode_finished:
            raise RuntimeError("cannot record steps after the episode has finished")
        pop = self.environment.config.population
        prey = np.asarray(prey_actions, dtype=np.float32)
        if predator_actions is None:
            predators = np.zeros((pop.max_predators, PREDATOR_ACTION_SIZE), dtype=np.float32)
        else:
            predators = np.asarray(predator_actions, dtype=np.float32)

        result = self.environment.step(prey, predators)
        # Store the effective action, not a potentially out-of-range caller input.
        self._prey_actions.append(np.clip(prey, -1, 1).copy())
        self._predator_actions.append(np.clip(predators, -1, 1).copy())
        self._prey_rewards.append(result.prey_rewards.copy())
        self._predator_rewards.append(result.predator_rewards.copy())
        self._prey_alive.append(result.prey_alive.copy())
        self._predator_alive.append(result.predator_alive.copy())
        self._food_active.append(self.environment.food_active.copy())
        self._prey_meal_reserve.append(self.environment.prey_meal_reserve.copy())
        self._predator_capture_reserve.append(
            self.environment.predator_capture_reserve.copy()
        )
        self._food_spawn_accumulator.append(self.environment.food_spawn_accumulator)
        self._prey_died.append(result.prey_died.copy())
        self._predator_died.append(result.predator_died.copy())
        self._terminated.append(result.terminated)
        self._truncated.append(result.truncated)
        self._frames.append(self.environment.viewer_frame())
        self._episode_finished = result.terminated or result.truncated
        return result

    def save(self, path: str | Path) -> Path:
        """Write the trajectory as a compressed, non-pickle NPZ archive."""
        destination = Path(path)
        pop = self.environment.config.population
        metrics_data, metrics_offsets = _pack_json_records(
            [frame["metrics"] for frame in self._frames]
        )
        metadata: dict[str, object] = {
            "config": self.environment.config_dict(),
            "frame_count": len(self._frames),
            "step_count": self.step_count,
        }
        if self.policy_name is not None:
            metadata["policy"] = self.policy_name
        arrays: dict[str, NDArray] = {
            "format_version": np.asarray(FORMAT_VERSION, dtype=np.int16),
            "viewer_protocol": np.asarray(VIEWER_PROTOCOL, dtype=np.int16),
            "seed": np.asarray(self.seed, dtype=np.int64),
            "metadata_json": _utf8(metadata),
            "prey_actions": _stack(
                self._prey_actions, (pop.max_prey, PREY_ACTION_SIZE), np.dtype(np.float32)
            ),
            "predator_actions": _stack(
                self._predator_actions,
                (pop.max_predators, PREDATOR_ACTION_SIZE),
                np.dtype(np.float32),
            ),
            "prey_rewards": _stack(
                self._prey_rewards, (pop.max_prey,), np.dtype(np.float32)
            ),
            "predator_rewards": _stack(
                self._predator_rewards, (pop.max_predators,), np.dtype(np.float32)
            ),
            "prey_alive": np.stack(self._prey_alive).astype(np.bool_, copy=False),
            "predator_alive": np.stack(self._predator_alive).astype(np.bool_, copy=False),
            "food_active": np.stack(self._food_active).astype(np.bool_, copy=False),
            "prey_meal_reserve": np.stack(self._prey_meal_reserve).astype(
                np.int32, copy=False
            ),
            "predator_capture_reserve": np.stack(
                self._predator_capture_reserve
            ).astype(np.int32, copy=False),
            "food_spawn_accumulator": np.asarray(
                self._food_spawn_accumulator, dtype=np.float64
            ),
            "prey_died": _stack(self._prey_died, (pop.max_prey,), np.dtype(np.bool_)),
            "predator_died": _stack(
                self._predator_died, (pop.max_predators,), np.dtype(np.bool_)
            ),
            "terminated": np.asarray(self._terminated, dtype=np.bool_),
            "truncated": np.asarray(self._truncated, dtype=np.bool_),
            "frame_steps": np.asarray([frame["step"] for frame in self._frames], dtype=np.int64),
            "frame_metrics_json": metrics_data,
            "frame_metrics_offsets": metrics_offsets,
        }
        fish_fields = (
            "position",
            "velocity",
            "energy",
            "max_speed_multiplier",
            "radius_multiplier",
            "vision_range_multiplier",
        )
        arrays.update(_pack_ragged(self._frames, "prey", fish_fields))
        arrays.update(
            _pack_ragged(self._frames, "predators", fish_fields)
        )
        arrays.update(_pack_ragged(self._frames, "food", ("position", "velocity")))
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **arrays)
        if destination.suffix != ".npz":
            destination = destination.with_name(destination.name + ".npz")
        return destination


def _pack_json_records(records: list[object]) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    chunks = [_utf8(record) for record in records]
    offsets = np.zeros(len(chunks) + 1, dtype=np.int64)
    for index, chunk in enumerate(chunks):
        offsets[index + 1] = offsets[index] + len(chunk)
    data = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint8)
    return data, offsets


@dataclass(slots=True)
class ReplayTrajectory:
    """A validated in-memory view of a trajectory archive."""

    config: EnvironmentConfig
    seed: int
    arrays: dict[str, NDArray]
    metadata: dict[str, object]

    @classmethod
    def load(cls, path: str | Path) -> ReplayTrajectory:
        try:
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
        except (OSError, ValueError) as error:
            raise ReplayFormatError(f"could not load replay: {error}") from error
        required = {
            "format_version", "viewer_protocol", "seed", "metadata_json", "prey_actions",
            "predator_actions", "prey_rewards", "predator_rewards", "prey_alive",
            "predator_alive", "prey_died", "predator_died", "terminated", "truncated",
            "frame_steps", "frame_metrics_json", "frame_metrics_offsets",
        }
        required.update(
            f"frame_{group}_{field}"
            for group, fields in {
                "prey": ("offsets", "position", "velocity", "energy"),
                "predators": ("offsets", "position", "velocity", "energy"),
                "food": ("offsets", "position", "velocity"),
            }.items()
            for field in fields
        )
        missing = required - arrays.keys()
        if missing:
            raise ReplayFormatError(f"replay is missing fields: {', '.join(sorted(missing))}")
        if arrays["format_version"].shape != () or int(arrays["format_version"]) != FORMAT_VERSION:
            raise ReplayFormatError("unsupported replay format version")
        if arrays["viewer_protocol"].shape != () or int(arrays["viewer_protocol"]) != VIEWER_PROTOCOL:
            raise ReplayFormatError("unsupported viewer protocol")
        metadata = _decode_utf8(arrays["metadata_json"])
        if not isinstance(metadata, dict) or not isinstance(metadata.get("config"), dict):
            raise ReplayFormatError("metadata must contain an environment config")
        trajectory = cls(
            config=_config_from_dict(metadata["config"]),
            seed=int(arrays["seed"]),
            arrays=arrays,
            metadata=metadata,
        )
        trajectory._validate_shapes()
        return trajectory

    @property
    def step_count(self) -> int:
        return int(self.arrays["prey_actions"].shape[0])

    @property
    def frame_count(self) -> int:
        return int(self.arrays["frame_steps"].shape[0])

    def _validate_shapes(self) -> None:
        pop, steps, frames = self.config.population, self.step_count, self.frame_count
        shapes = {
            "prey_actions": (steps, pop.max_prey, PREY_ACTION_SIZE),
            "predator_actions": (steps, pop.max_predators, PREDATOR_ACTION_SIZE),
            "prey_rewards": (steps, pop.max_prey),
            "predator_rewards": (steps, pop.max_predators),
            "prey_alive": (steps + 1, pop.max_prey),
            "predator_alive": (steps + 1, pop.max_predators),
            "prey_died": (steps, pop.max_prey),
            "predator_died": (steps, pop.max_predators),
            "terminated": (steps,),
            "truncated": (steps,),
        }
        ecology_shapes = {
            "food_active": (frames, pop.max_food),
            "prey_meal_reserve": (frames, pop.max_prey),
            "predator_capture_reserve": (frames, pop.max_predators),
            "food_spawn_accumulator": (frames,),
        }
        present_ecology_fields = ecology_shapes.keys() & self.arrays.keys()
        if present_ecology_fields and len(present_ecology_fields) != len(ecology_shapes):
            raise ReplayFormatError("replay has an incomplete ecological state extension")
        if present_ecology_fields:
            shapes.update(ecology_shapes)
        for name, expected in shapes.items():
            if self.arrays[name].shape != expected:
                raise ReplayFormatError(f"{name} has shape {self.arrays[name].shape}, expected {expected}")
        if frames != steps + 1:
            raise ReplayFormatError("a replay must contain one initial frame and one per step")
        self._validate_offsets("metrics", frames, len(self.arrays["frame_metrics_json"]))
        for group in ("prey", "predators", "food"):
            size = len(self.arrays[f"frame_{group}_position"])
            self._validate_offsets(group, frames, size)
            for field in ("velocity",) + (() if group == "food" else ("energy",)):
                if len(self.arrays[f"frame_{group}_{field}"]) != size:
                    raise ReplayFormatError(f"inconsistent packed {group} frame fields")
            if group != "food":
                trait_names = (
                    "max_speed_multiplier",
                    "radius_multiplier",
                    "vision_range_multiplier",
                )
                present = [f"frame_{group}_{name}" in self.arrays for name in trait_names]
                if any(present) and not all(present):
                    raise ReplayFormatError(f"incomplete packed {group} trait fields")
                for name in trait_names:
                    if present[0] and len(self.arrays[f"frame_{group}_{name}"]) != size:
                        raise ReplayFormatError(f"inconsistent packed {group} {name}")

    def _validate_offsets(self, group: str, frames: int, packed_size: int) -> None:
        name = "frame_metrics_offsets" if group == "metrics" else f"frame_{group}_offsets"
        offsets = self.arrays[name]
        if (
            offsets.shape != (frames + 1,)
            or offsets.dtype.kind not in "iu"
            or offsets[0] != 0
            or offsets[-1] != packed_size
            or np.any(np.diff(offsets) < 0)
        ):
            raise ReplayFormatError(f"invalid {group} frame offsets")

    def iter_frames(self) -> Iterator[dict[str, object]]:
        """Yield protocol-1 dictionaries directly consumable by the browser viewer."""
        for index in range(self.frame_count):
            yield self.frame(index)

    def frame(self, index: int) -> dict[str, object]:
        if not -self.frame_count <= index < self.frame_count:
            raise IndexError("frame index out of range")
        index %= self.frame_count
        metrics_offsets = self.arrays["frame_metrics_offsets"]
        metrics_data = self.arrays["frame_metrics_json"]
        start, stop = int(metrics_offsets[index]), int(metrics_offsets[index + 1])
        metrics = _decode_utf8(metrics_data[start:stop])
        return {
            "protocol": VIEWER_PROTOCOL,
            "step": int(self.arrays["frame_steps"][index]),
            "world_size": self.config.world_size,
            "prey": self._frame_group(index, "prey", has_energy=True),
            "predators": self._frame_group(index, "predators", has_energy=True),
            "food": self._frame_group(index, "food", has_energy=False),
            "metrics": metrics,
        }

    def _frame_group(self, index: int, group: str, *, has_energy: bool) -> dict[str, object]:
        offsets = self.arrays[f"frame_{group}_offsets"]
        selection = slice(int(offsets[index]), int(offsets[index + 1]))
        result = {
            "position": self.arrays[f"frame_{group}_position"][selection].tolist(),
            "velocity": self.arrays[f"frame_{group}_velocity"][selection].tolist(),
        }
        if group != "food":
            alive_name = "predator_alive" if group == "predators" else "prey_alive"
            result["id"] = np.flatnonzero(self.arrays[alive_name][index]).tolist()
        if has_energy:
            result["energy"] = self.arrays[f"frame_{group}_energy"][selection, 0].tolist()
            for name in (
                "max_speed_multiplier",
                "radius_multiplier",
                "vision_range_multiplier",
            ):
                key = f"frame_{group}_{name}"
                if key in self.arrays:
                    result[name] = self.arrays[key][selection, 0].tolist()
        return result

    def verify_reproduction(self) -> bool:
        """Replay recorded actions and require exact deterministic transition outcomes."""
        environment = FishTankEnvironment(self.config)
        initial = environment.reset(seed=self.seed)
        self._assert_equal("initial prey alive", initial.prey_alive, self.arrays["prey_alive"][0])
        self._assert_equal(
            "initial predator alive", initial.predator_alive, self.arrays["predator_alive"][0]
        )
        self._assert_ecology_state(environment, 0)
        if environment.viewer_frame() != self.frame(0):
            raise ReplayMismatchError("initial viewer frame differs")
        for step in range(self.step_count):
            result = environment.step(
                self.arrays["prey_actions"][step], self.arrays["predator_actions"][step]
            )
            for label, actual, recorded in (
                ("prey rewards", result.prey_rewards, self.arrays["prey_rewards"][step]),
                ("predator rewards", result.predator_rewards, self.arrays["predator_rewards"][step]),
                ("prey alive", result.prey_alive, self.arrays["prey_alive"][step + 1]),
                ("predator alive", result.predator_alive, self.arrays["predator_alive"][step + 1]),
                ("prey died", result.prey_died, self.arrays["prey_died"][step]),
                ("predator died", result.predator_died, self.arrays["predator_died"][step]),
            ):
                self._assert_equal(f"step {step + 1} {label}", actual, recorded)
            if result.terminated != bool(self.arrays["terminated"][step]):
                raise ReplayMismatchError(f"step {step + 1} terminated flag differs")
            if result.truncated != bool(self.arrays["truncated"][step]):
                raise ReplayMismatchError(f"step {step + 1} truncated flag differs")
            if environment.viewer_frame() != self.frame(step + 1):
                raise ReplayMismatchError(f"step {step + 1} viewer frame differs")
            self._assert_ecology_state(environment, step + 1)
        return True

    def _assert_ecology_state(
        self, environment: FishTankEnvironment, frame: int
    ) -> None:
        if "food_active" not in self.arrays:
            return
        for label, actual, recorded in (
            ("food active", environment.food_active, self.arrays["food_active"][frame]),
            (
                "prey meal reserve",
                environment.prey_meal_reserve,
                self.arrays["prey_meal_reserve"][frame],
            ),
            (
                "predator capture reserve",
                environment.predator_capture_reserve,
                self.arrays["predator_capture_reserve"][frame],
            ),
        ):
            self._assert_equal(f"frame {frame} {label}", actual, recorded)
        if (
            environment.food_spawn_accumulator
            != self.arrays["food_spawn_accumulator"][frame]
        ):
            raise ReplayMismatchError(f"frame {frame} food spawn accumulator differs")

    @staticmethod
    def _assert_equal(label: str, actual: NDArray, recorded: NDArray) -> None:
        if not np.array_equal(actual, recorded):
            raise ReplayMismatchError(f"{label} differs")
