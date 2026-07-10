from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .environment import FishTankEnvironment
from .experiments import CheckpointPolicyPair
from .training.policy import RecurrentActorCritic, RecurrentState


class InspectableCheckpointPolicyPair:
    """Viewer/recording wrapper around the shared deterministic checkpoint adapter."""

    def __init__(
        self,
        prey_checkpoint: str | Path,
        predator_checkpoint: str | Path | None = None,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.adapter = CheckpointPolicyPair(
            Path(prey_checkpoint),
            Path(predator_checkpoint) if predator_checkpoint is not None else None,
            device=device,
        )

    @property
    def label(self) -> str:
        prey = "gru" if isinstance(self.adapter.prey, RecurrentActorCritic) else "ff"
        if self.adapter.predators is None:
            predators = "none"
        else:
            predators = (
                "gru" if isinstance(self.adapter.predators, RecurrentActorCritic) else "ff"
            )
        return f"checkpoint {prey}/{predators}"

    def act(self, environment: FishTankEnvironment) -> tuple[np.ndarray, np.ndarray]:
        return self.adapter.act(environment)

    def reset(self) -> None:
        self.adapter.prey_state = None
        self.adapter.predator_state = None

    def mask_dead(self, environment: FishTankEnvironment) -> None:
        self.adapter.prey_state = self._masked(
            self.adapter.prey_state, environment.prey_alive
        )
        self.adapter.predator_state = self._masked(
            self.adapter.predator_state, environment.predator_alive
        )

    def recurrent_state(self, entity_type: str, agent_id: int) -> dict[str, object] | None:
        state = (
            self.adapter.prey_state
            if entity_type == "prey"
            else self.adapter.predator_state
            if entity_type == "predator"
            else None
        )
        if state is None or not 0 <= agent_id < state.actor.shape[0]:
            return None
        actor = state.actor[agent_id].detach().cpu()
        critic = state.critic[agent_id].detach().cpu()
        return {
            "hidden_size": int(actor.shape[0]),
            "actor": actor.tolist(),
            "critic": critic.tolist(),
            "actor_norm": float(torch.linalg.vector_norm(actor)),
            "critic_norm": float(torch.linalg.vector_norm(critic)),
        }

    @staticmethod
    def _masked(state: RecurrentState | None, alive: np.ndarray) -> RecurrentState | None:
        if state is None:
            return None
        keep = torch.as_tensor(alive, device=state.actor.device, dtype=torch.bool)
        return state.masked(keep)


__all__ = ["InspectableCheckpointPolicyPair"]
