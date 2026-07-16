# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | foraging | default | uniform | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | foraging | sparse_resources | uniform | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | default | uniform | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | sparse_resources | uniform | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | default | uniform | 0.000 | 11.000 ± 2.056 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | sparse_resources | uniform | 0.000 | 8.200 ± 1.900 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | default | uniform | 0.000 | 7.800 ± 1.440 | 3.400 ± 2.600 | 0.858 ± 0.108 | 1.000 ± 0.000 | 0.775 ± 0.383 |
| local-heuristic | ecosystem | sparse_resources | uniform | 0.000 | 8.800 ± 3.244 | 4.800 ± 1.900 | 0.800 ± 0.079 | 1.000 ± 0.000 | 0.971 ± 0.056 |
| selected-ff | foraging | default | uniform | 0.000 | 5.800 ± 1.300 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | sparse_resources | uniform | 0.000 | 7.800 ± 1.900 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | default | uniform | 0.000 | 7.600 ± 3.593 | 0.800 ± 1.143 | 0.967 ± 0.048 | 1.000 ± 0.000 | 0.300 ± 0.392 |
| selected-ff | ecosystem | sparse_resources | uniform | 0.000 | 6.800 ± 2.093 | 1.800 ± 1.440 | 0.925 ± 0.060 | 1.000 ± 0.000 | 0.800 ± 0.392 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | foraging | default | n/a | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | foraging | sparse_resources | 3.634 ± 0.000 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | ecosystem | default | 3.634 ± 0.000 | n/a | -0.004 ± 0.006 | -0.002 ± 0.003 | 0.251 ± 0.004 | 57.400 ± 0.480 | n/a | n/a |
| random | ecosystem | sparse_resources | 3.634 ± 0.000 | n/a | -0.004 ± 0.006 | -0.002 ± 0.003 | 0.251 ± 0.004 | 57.400 ± 0.480 | n/a | n/a |
| local-heuristic | foraging | default | 0.546 ± 0.114 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | foraging | sparse_resources | 0.763 ± 0.208 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | ecosystem | default | 0.679 ± 0.080 | 0.443 ± 0.250 | -0.074 ± 0.021 | 0.032 ± 0.026 | 0.001 ± 0.000 | 1.900 ± 1.329 | n/a | n/a |
| local-heuristic | ecosystem | sparse_resources | 0.716 ± 0.300 | 0.337 ± 0.106 | -0.073 ± 0.007 | 0.033 ± 0.008 | 0.001 ± 0.000 | 2.500 ± 1.028 | n/a | n/a |
| selected-ff | foraging | default | 0.542 ± 0.107 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | foraging | sparse_resources | 0.419 ± 0.087 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | ecosystem | default | 0.522 ± 0.264 | 0.821 ± 0.792 | -0.034 ± 0.013 | 0.085 ± 0.007 | 0.000 ± 0.000 | 0.700 ± 0.500 | n/a | n/a |
| selected-ff | ecosystem | sparse_resources | 0.520 ± 0.251 | 0.756 ± 0.457 | -0.037 ± 0.004 | 0.082 ± 0.008 | 0.000 ± 0.000 | 0.900 ± 0.720 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | foraging | default | 11.000 ± 2.056 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | sparse_resources | 8.000 ± 1.640 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | default | 7.600 ± 1.592 | 3.400 ± 2.600 | -0.142 ± 0.108 | 0.775 ± 0.383 |
| local-heuristic | ecosystem | sparse_resources | 8.600 ± 3.197 | 4.800 ± 1.900 | -0.200 ± 0.079 | 0.971 ± 0.056 |
| selected-ff | foraging | default | 5.800 ± 1.300 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | sparse_resources | 7.600 ± 2.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | default | 7.400 ± 3.801 | 0.800 ± 1.143 | -0.033 ± 0.048 | 0.300 ± 0.392 |
| selected-ff | ecosystem | sparse_resources | 6.600 ± 1.920 | 1.800 ± 1.440 | -0.075 ± 0.060 | 0.800 ± 0.392 |
