from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class EntityKind(IntEnum):
    FOOD = 0
    PREY = 1
    PREDATOR = 2


ENTITY_FEATURE_SIZE = 16
SELF_FEATURE_SIZE = 15
PREY_ACTION_SIZE = 3
PREDATOR_ACTION_SIZE = 4


@dataclass(slots=True)
class StepResult:
    prey_observations: np.ndarray
    predator_observations: np.ndarray
    prey_rewards: np.ndarray
    predator_rewards: np.ndarray
    prey_alive: np.ndarray
    predator_alive: np.ndarray
    prey_died: np.ndarray
    predator_died: np.ndarray
    terminated: bool
    truncated: bool
    info: dict[str, int | float | str]
