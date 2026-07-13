from fish_tank.config import EnvironmentConfig, PopulationConfig
from fish_tank.environment import FishTankEnvironment
from fish_tank.record import record_episode
from fish_tank.replay import ReplayTrajectory
from fish_tank.schema import PREDATOR_ACTION_SIZE, PREY_ACTION_SIZE
from fish_tank.training.policy import ActorCritic
from fish_tank.training.ppo import PPOTrainer


def save_policy(path, observation_size, action_size) -> None:
    PPOTrainer(
        ActorCritic(observation_size, action_size, hidden_sizes=(8,))
    ).save_checkpoint(path)


def test_record_episode_creates_reproducible_replay(tmp_path) -> None:
    config = EnvironmentConfig(
        episode_seconds=1 / 30,
        population=PopulationConfig(
            prey=2, predators=1, food=3, max_prey=3, max_predators=2, max_food=4
        ),
    )
    destination = record_episode(
        tmp_path / "episode.npz",
        config=config,
        seed=44,
        policy_name="heuristic",
    )
    trajectory = ReplayTrajectory.load(destination)
    assert trajectory.seed == 44
    assert trajectory.step_count == config.max_steps
    assert trajectory.verify_reproduction()
    assert trajectory.metadata["policy"] == "heuristic"


def test_record_episode_accepts_checkpoint_policy_pair(tmp_path) -> None:
    config = EnvironmentConfig(
        episode_seconds=1 / 60,
        population=PopulationConfig(
            prey=1, predators=1, food=1, max_prey=2, max_predators=2, max_food=2
        ),
    )
    observation_size = FishTankEnvironment(config).observation_size
    prey_path = tmp_path / "prey.pt"
    predator_path = tmp_path / "predator.pt"
    save_policy(prey_path, observation_size, PREY_ACTION_SIZE)
    save_policy(predator_path, observation_size, PREDATOR_ACTION_SIZE)

    destination = record_episode(
        tmp_path / "checkpoint-episode.npz",
        config=config,
        seed=9,
        policy_name="checkpoint",
        prey_checkpoint=prey_path,
        predator_checkpoint=predator_path,
    )
    trajectory = ReplayTrajectory.load(destination)

    assert trajectory.metadata["policy"] == "checkpoint ff/ff"
    assert trajectory.verify_reproduction()
