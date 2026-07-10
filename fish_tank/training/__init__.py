"""PyTorch building blocks for shared-policy multi-agent PPO."""

from .policy import (
    ActorCritic,
    PolicyOutput,
    RecurrentActorCritic,
    RecurrentPolicyOutput,
    RecurrentState,
)
from .ppo import PPOConfig, PPOMetrics, PPOTrainer, RecurrentPPOTrainer
from .rollout import RecurrentRolloutBatch, RolloutBatch, RolloutStorage
from .collector import (
    CENTRALIZED_FEATURE_SIZE,
    CollectedRollouts,
    CollectionMetrics,
    RolloutCollector,
    aggregate_centralized_features,
)
from .imitation import (
    ExpertDataset,
    ImitationMetrics,
    clone_actor,
    collect_expert_datasets,
    make_policy,
)

__all__ = [
    "ActorCritic",
    "CENTRALIZED_FEATURE_SIZE",
    "CollectedRollouts",
    "CollectionMetrics",
    "ExpertDataset",
    "ImitationMetrics",
    "PPOConfig",
    "PPOMetrics",
    "PPOTrainer",
    "PolicyOutput",
    "RecurrentActorCritic",
    "RecurrentPolicyOutput",
    "RecurrentPPOTrainer",
    "RecurrentRolloutBatch",
    "RecurrentState",
    "RolloutBatch",
    "RolloutCollector",
    "RolloutStorage",
    "aggregate_centralized_features",
    "clone_actor",
    "collect_expert_datasets",
    "make_policy",
]
