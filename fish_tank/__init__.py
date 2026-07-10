"""Authoritative headless fish-tank reinforcement-learning environment."""

from .config import EnvironmentConfig
from .environment import FishTankEnvironment

__all__ = ["EnvironmentConfig", "FishTankEnvironment"]
