# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | foraging | depth_biased_food | depth_biased | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | foraging | low_population | uniform | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | depth_biased_food | depth_biased | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | low_population | uniform | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | depth_biased_food | depth_biased | 0.000 | 8.400 ± 2.200 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | low_population | uniform | 0.000 | 3.400 ± 1.176 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | depth_biased_food | depth_biased | 0.000 | 7.400 ± 2.673 | 5.200 ± 0.733 | 0.783 ± 0.031 | 1.000 ± 0.000 | 0.938 ± 0.075 |
| local-heuristic | ecosystem | low_population | uniform | 0.000 | 5.000 ± 1.859 | 1.600 ± 1.329 | 0.867 ± 0.111 | 1.000 ± 0.000 | 0.800 ± 0.392 |
| selected-ff | foraging | depth_biased_food | depth_biased | 0.000 | 4.400 ± 1.920 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | low_population | uniform | 0.000 | 3.800 ± 1.568 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | depth_biased_food | depth_biased | 0.000 | 7.400 ± 1.920 | 2.400 ± 0.999 | 0.900 ± 0.042 | 1.000 ± 0.000 | 0.933 ± 0.131 |
| selected-ff | ecosystem | low_population | uniform | 0.000 | 4.400 ± 1.592 | 0.800 ± 0.733 | 0.933 ± 0.061 | 1.000 ± 0.000 | 0.600 ± 0.480 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | foraging | depth_biased_food | 3.640 ± 0.000 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | foraging | low_population | n/a | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | ecosystem | depth_biased_food | 3.633 ± 0.000 | n/a | -0.004 ± 0.006 | -0.002 ± 0.003 | 0.251 ± 0.004 | 57.400 ± 0.480 | n/a | n/a |
| random | ecosystem | low_population | 1.817 ± 0.000 | n/a | 0.002 ± 0.009 | -0.006 ± 0.005 | 0.255 ± 0.003 | 57.800 ± 0.392 | n/a | n/a |
| local-heuristic | foraging | depth_biased_food | 0.729 ± 0.164 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | foraging | low_population | 0.967 ± 0.370 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | ecosystem | depth_biased_food | 0.793 ± 0.286 | 0.279 ± 0.035 | -0.071 ± 0.012 | 0.035 ± 0.010 | 0.001 ± 0.000 | 2.800 ± 0.500 | n/a | n/a |
| local-heuristic | ecosystem | low_population | 0.596 ± 0.219 | 0.468 ± 0.239 | -0.081 ± 0.030 | 0.035 ± 0.028 | 0.000 ± 0.000 | 1.600 ± 1.329 | n/a | n/a |
| selected-ff | foraging | depth_biased_food | 1.063 ± 0.957 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | foraging | low_population | 0.531 ± 0.225 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | ecosystem | depth_biased_food | 0.428 ± 0.157 | 0.622 ± 0.296 | -0.030 ± 0.007 | 0.079 ± 0.008 | 0.000 ± 0.000 | 1.300 ± 0.500 | n/a | n/a |
| selected-ff | ecosystem | low_population | 0.427 ± 0.210 | 0.512 ± 0.202 | -0.029 ± 0.025 | 0.100 ± 0.015 | 0.000 ± 0.000 | 0.800 ± 0.733 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | foraging | depth_biased_food | 8.200 ± 2.352 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | low_population | 3.400 ± 1.176 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | depth_biased_food | 7.200 ± 2.933 | 5.200 ± 0.733 | -0.217 ± 0.031 | 0.938 ± 0.075 |
| local-heuristic | ecosystem | low_population | 4.800 ± 1.900 | 1.600 ± 1.329 | -0.133 ± 0.111 | 0.800 ± 0.392 |
| selected-ff | foraging | depth_biased_food | 4.200 ± 1.686 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | low_population | 3.800 ± 1.568 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | depth_biased_food | 7.200 ± 1.900 | 2.400 ± 0.999 | -0.100 ± 0.042 | 0.933 ± 0.131 |
| selected-ff | ecosystem | low_population | 4.200 ± 1.568 | 0.800 ± 0.733 | -0.067 ± 0.061 | 0.600 ± 0.480 |
