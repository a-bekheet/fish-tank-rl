from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace

from .baselines import HeuristicPolicyPair
from .config import EnvironmentConfig, PopulationConfig
from .environment import FishTankEnvironment


def benchmark(config: EnvironmentConfig, *, steps: int = 1_000, warmup: int = 50) -> dict[str, float | int]:
    if steps <= 0 or warmup < 0:
        raise ValueError("steps must be positive and warmup cannot be negative")
    environment = FishTankEnvironment(config)
    policy = HeuristicPolicyPair()
    for _ in range(warmup):
        environment.step(*policy.act(environment))
    start = time.perf_counter()
    for _ in range(steps):
        environment.step(*policy.act(environment))
    elapsed = time.perf_counter() - start
    return {
        "steps": steps,
        "entities": (
            config.population.prey + config.population.predators + config.population.food
        ),
        "steps_per_second": steps / elapsed,
        "milliseconds_per_step": elapsed / steps * 1_000,
        "realtime_factor": steps / elapsed / config.physics_hz,
        "food_consumed": environment.food_consumed,
        "captures": environment.captures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the headless ecosystem hot path")
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--prey", type=int, default=24)
    parser.add_argument("--predators", type=int, default=4)
    parser.add_argument("--food", type=int, default=80)
    arguments = parser.parse_args()
    base = EnvironmentConfig()
    population = PopulationConfig(
        prey=arguments.prey,
        predators=arguments.predators,
        food=arguments.food,
        max_prey=max(base.population.max_prey, arguments.prey),
        max_predators=max(base.population.max_predators, arguments.predators),
        max_food=max(base.population.max_food, arguments.food),
    )
    config = replace(base, population=population)
    print(json.dumps({"config": asdict(population), "benchmark": benchmark(config, steps=arguments.steps, warmup=arguments.warmup)}, indent=2))


if __name__ == "__main__":
    main()
