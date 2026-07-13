from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fish_tank.config import CurriculumStage, EnvironmentConfig, PopulationConfig
from fish_tank.experiments import (
    CheckpointPairSpec,
    CheckpointPolicyPair,
    ExperimentConfig,
    confidence_statistic,
    report_markdown,
    run_experiment_matrix,
    write_report,
)
from fish_tank.environment import FishTankEnvironment
from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from fish_tank.training import (
    ActorCritic,
    PPOTrainer,
    RecurrentActorCritic,
    RecurrentPPOTrainer,
)


def short_environment() -> EnvironmentConfig:
    return EnvironmentConfig(
        episode_seconds=0.05,
        population=PopulationConfig(
            prey=2,
            predators=1,
            food=3,
            max_prey=3,
            max_predators=2,
            max_food=4,
        ),
    )


def test_confidence_statistic_uses_sample_deviation_and_handles_one_seed() -> None:
    statistic = confidence_statistic([1.0, 2.0, 3.0])
    assert statistic.mean == 2.0
    assert statistic.standard_deviation == 1.0
    assert statistic.samples == 3
    assert statistic.ci95_low == pytest.approx(2.0 - 1.96 / 3**0.5)
    assert confidence_statistic([4.0]).ci95_low == 4.0


def test_matrix_crosses_policy_stage_and_scenario_with_matched_seeds() -> None:
    config = ExperimentConfig(
        policies=("random", "heuristic"),
        stages=(CurriculumStage.FORAGING, CurriculumStage.ECOSYSTEM),
        scenarios=("tiny",),
        seeds=(11, 12),
        episode_seconds=0.05,
    )
    report = run_experiment_matrix(config, scenario_configs={"tiny": short_environment()})

    assert len(report.results) == 4
    assert all(result.seeds == (11, 12) for result in report.results)
    assert all(result.statistics["food_consumed"].samples == 2 for result in report.results)
    assert {result.stage for result in report.results} == {"foraging", "ecosystem"}
    assert {result.policy for result in report.results} == {"random", "heuristic"}
    assert all(result.food_distribution == "uniform" for result in report.results)
    assert len(report.comparisons) == 2
    assert all(comparison.baseline == "random" for comparison in report.comparisons)
    assert all(
        comparison.paired_statistics["food_consumed"].samples == 2
        for comparison in report.comparisons
    )
    markdown = report_markdown(report)
    assert "95% confidence intervals" in markdown
    assert "| random | foraging | tiny |" in markdown
    assert "Paired improvements over random" in markdown


def _save_policy(path: Path, observation_size: int, action_size: int) -> None:
    policy = ActorCritic(
        observation_size,
        action_size,
        critic_observation_size=observation_size + 4,
        hidden_sizes=(8,),
    )
    PPOTrainer(policy).save_checkpoint(path)


def _save_recurrent_policy(path: Path, observation_size: int, action_size: int) -> None:
    policy = RecurrentActorCritic(
        observation_size,
        action_size,
        critic_observation_size=observation_size + 4,
        hidden_size=8,
        encoder_size=6,
    )
    RecurrentPPOTrainer(policy).save_checkpoint(path)


def test_checkpoint_adapter_and_machine_readable_report(tmp_path) -> None:
    environment = short_environment()
    observation_size = FishTankEnvironment(environment).observation_size
    prey_path = tmp_path / "prey.pt"
    predator_path = tmp_path / "predator.pt"
    _save_policy(prey_path, observation_size, PREY_ACTION_SIZE)
    _save_policy(predator_path, observation_size, PREDATOR_ACTION_SIZE)
    policy = CheckpointPolicyPair(prey_path, predator_path)

    instance = FishTankEnvironment(environment)
    prey_actions, predator_actions = policy.act(instance)
    assert prey_actions.shape == (environment.population.max_prey, PREY_ACTION_SIZE)
    assert predator_actions.shape == (environment.population.max_predators, PREDATOR_ACTION_SIZE)

    report = run_experiment_matrix(
        ExperimentConfig(
            policies=("checkpoint",),
            stages=(CurriculumStage.ECOSYSTEM,),
            scenarios=("tiny",),
            seeds=(5,),
            episode_seconds=0.05,
            prey_checkpoint=prey_path,
            predator_checkpoint=predator_path,
        ),
        scenario_configs={"tiny": environment},
    )
    json_path, markdown_path = write_report(report, tmp_path / "report")
    payload = json.loads(json_path.read_text())
    assert payload["protocol"] == 1
    assert payload["results"][0]["policy"] == "checkpoint"
    assert markdown_path.read_text().startswith("# Fish Tank RL experiment report")


def test_checkpoint_adapter_auto_detects_mixed_policy_types_and_resets_dead_state(
    tmp_path,
) -> None:
    environment = FishTankEnvironment(short_environment())
    observation_size = environment.observation_size
    prey_path = tmp_path / "prey-gru.pt"
    predator_path = tmp_path / "predator-feed-forward.pt"
    _save_recurrent_policy(prey_path, observation_size, PREY_ACTION_SIZE)
    _save_policy(predator_path, observation_size, PREDATOR_ACTION_SIZE)
    policy = CheckpointPolicyPair(prey_path, predator_path)

    assert isinstance(policy.prey, RecurrentActorCritic)
    assert isinstance(policy.predators, ActorCritic)
    original_observation = environment.prey_observations[0].copy()
    policy.act(environment)
    assert policy.prey_state is not None

    environment.prey_alive[0] = False
    environment.prey_observations[0] = 0
    dead_actions, _ = policy.act(environment)
    assert np.all(dead_actions[0] == 0)
    assert policy.prey_state is not None
    assert np.all(policy.prey_state.actor[0].cpu().numpy() == 0)
    assert np.all(policy.prey_state.critic[0].cpu().numpy() == 0)

    # Revival is not a standard episode rule, but it proves the adapter starts a
    # reused slot from the same zero state as a brand-new policy instance.
    environment.prey_alive[0] = True
    environment.prey_observations[0] = original_observation
    revived_actions, _ = policy.act(environment)
    fresh = CheckpointPolicyPair(prey_path, predator_path)
    fresh_actions, _ = fresh.act(environment)
    np.testing.assert_allclose(revived_actions[0], fresh_actions[0], atol=1e-7)


def test_named_feed_forward_and_recurrent_checkpoints_share_matrix_seeds(tmp_path) -> None:
    environment = short_environment()
    observation_size = FishTankEnvironment(environment).observation_size
    feed_forward = tmp_path / "feed-forward.pt"
    recurrent = tmp_path / "recurrent.pt"
    _save_policy(feed_forward, observation_size, PREY_ACTION_SIZE)
    _save_recurrent_policy(recurrent, observation_size, PREY_ACTION_SIZE)

    report = run_experiment_matrix(
        ExperimentConfig(
            policies=("random", "feed-forward", "gru"),
            stages=(CurriculumStage.FORAGING,),
            scenarios=("tiny",),
            seeds=(21, 22),
            episode_seconds=0.05,
            checkpoints=(
                CheckpointPairSpec("feed-forward", feed_forward),
                CheckpointPairSpec("gru", recurrent),
            ),
        ),
        scenario_configs={"tiny": environment},
    )

    assert [result.policy for result in report.results] == ["random", "feed-forward", "gru"]
    assert all(result.seeds == (21, 22) for result in report.results)
    assert {comparison.policy for comparison in report.comparisons} == {"feed-forward", "gru"}
