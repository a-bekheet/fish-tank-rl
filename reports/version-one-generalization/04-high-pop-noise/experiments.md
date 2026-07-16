# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | foraging | high_population | uniform | 0.000 | 0.400 ± 0.480 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | foraging | observation_noise | uniform | 0.030 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | high_population | uniform | 0.000 | 0.400 ± 0.480 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | observation_noise | uniform | 0.030 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | high_population | uniform | 0.000 | 17.600 ± 3.011 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | observation_noise | uniform | 0.030 | 8.800 ± 2.659 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | high_population | uniform | 0.000 | 19.200 ± 2.093 | 9.200 ± 1.999 | 0.808 ± 0.042 | 1.000 ± 0.000 | 0.965 ± 0.043 |
| local-heuristic | ecosystem | observation_noise | uniform | 0.030 | 8.000 ± 1.859 | 4.200 ± 1.686 | 0.825 ± 0.070 | 1.000 ± 0.000 | 0.971 ± 0.056 |
| selected-ff | foraging | high_population | uniform | 0.000 | 12.400 ± 5.353 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | observation_noise | uniform | 0.030 | 7.600 ± 2.018 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | high_population | uniform | 0.000 | 13.200 ± 1.300 | 3.800 ± 2.432 | 0.921 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| selected-ff | ecosystem | observation_noise | uniform | 0.030 | 5.400 ± 2.111 | 2.000 ± 1.386 | 0.917 ± 0.058 | 1.000 ± 0.000 | 0.710 ± 0.362 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | foraging | high_population | 7.275 ± 0.001 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | foraging | observation_noise | 3.633 ± 0.000 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | ecosystem | high_population | 7.262 ± 0.022 | n/a | -0.001 ± 0.002 | 0.000 ± 0.004 | 0.250 ± 0.006 | 57.350 ± 0.427 | n/a | n/a |
| random | ecosystem | observation_noise | n/a | n/a | -0.004 ± 0.006 | -0.002 ± 0.003 | 0.251 ± 0.004 | 57.400 ± 0.480 | n/a | n/a |
| local-heuristic | foraging | high_population | 0.677 ± 0.139 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | foraging | observation_noise | 0.720 ± 0.234 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | ecosystem | high_population | 0.538 ± 0.074 | 0.318 ± 0.062 | -0.068 ± 0.003 | 0.025 ± 0.001 | 0.001 ± 0.000 | 2.400 ± 0.571 | n/a | n/a |
| local-heuristic | ecosystem | observation_noise | 0.701 ± 0.201 | 0.487 ± 0.402 | -0.057 ± 0.008 | 0.031 ± 0.007 | 0.001 ± 0.000 | 2.200 ± 0.960 | n/a | n/a |
| selected-ff | foraging | high_population | 0.552 ± 0.244 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | foraging | observation_noise | 0.438 ± 0.162 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | ecosystem | high_population | 0.403 ± 0.024 | 1.002 ± 0.684 | -0.023 ± 0.002 | 0.076 ± 0.004 | 0.000 ± 0.000 | 0.950 ± 0.608 | n/a | n/a |
| selected-ff | ecosystem | observation_noise | 0.678 ± 0.377 | 0.635 ± 0.371 | -0.032 ± 0.011 | 0.083 ± 0.009 | 0.001 ± 0.000 | 1.200 ± 0.909 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | foraging | high_population | 17.200 ± 3.417 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | observation_noise | 8.600 ± 2.673 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | high_population | 18.800 ± 2.269 | 9.200 ± 1.999 | -0.192 ± 0.042 | 0.965 ± 0.043 |
| local-heuristic | ecosystem | observation_noise | 8.000 ± 1.859 | 4.200 ± 1.686 | -0.175 ± 0.070 | 0.971 ± 0.056 |
| selected-ff | foraging | high_population | 12.000 ± 5.296 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | observation_noise | 7.400 ± 2.111 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | high_population | 12.800 ± 1.440 | 3.800 ± 2.432 | -0.079 ± 0.051 | 1.000 ± 0.000 |
| selected-ff | ecosystem | observation_noise | 5.400 ± 2.111 | 2.000 ± 1.386 | -0.083 ± 0.058 | 0.710 ± 0.362 |
