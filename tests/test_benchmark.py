from fish_tank.benchmark import benchmark
from fish_tank.config import EnvironmentConfig, PopulationConfig


def test_benchmark_reports_throughput_and_population() -> None:
    config = EnvironmentConfig(
        population=PopulationConfig(
            prey=2, predators=1, food=3, max_prey=3, max_predators=2, max_food=4
        )
    )
    result = benchmark(config, steps=2, warmup=0)
    assert result["steps"] == 2
    assert result["entities"] == 6
    assert result["steps_per_second"] > 0
    assert result["milliseconds_per_step"] > 0
