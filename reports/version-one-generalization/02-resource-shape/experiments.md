# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | foraging | dense_resources | uniform | 0.000 | 0.400 ± 0.480 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | foraging | clustered_food | clustered | 0.000 | 0.400 ± 0.480 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | dense_resources | uniform | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | clustered_food | clustered | 0.000 | 0.600 ± 1.176 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | dense_resources | uniform | 0.000 | 10.200 ± 2.867 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | clustered_food | clustered | 0.000 | 21.600 ± 4.139 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | dense_resources | uniform | 0.000 | 11.000 ± 2.400 | 3.000 ± 0.620 | 0.875 ± 0.026 | 1.000 ± 0.000 | 0.950 ± 0.098 |
| local-heuristic | ecosystem | clustered_food | clustered | 0.000 | 17.400 ± 3.074 | 7.000 ± 2.056 | 0.708 ± 0.086 | 1.000 ± 0.000 | 0.917 ± 0.127 |
| selected-ff | foraging | dense_resources | uniform | 0.000 | 4.000 ± 1.753 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | clustered_food | clustered | 0.000 | 1.400 ± 0.999 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | dense_resources | uniform | 0.000 | 7.800 ± 3.473 | 2.000 ± 0.620 | 0.917 ± 0.026 | 1.000 ± 0.000 | 0.950 ± 0.098 |
| selected-ff | ecosystem | clustered_food | clustered | 0.000 | 1.400 ± 0.999 | 1.800 ± 1.440 | 0.925 ± 0.060 | 1.000 ± 0.000 | 0.760 ± 0.380 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | foraging | dense_resources | 3.634 ± 0.001 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | foraging | clustered_food | 3.634 ± 0.001 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | ecosystem | dense_resources | 3.633 ± 0.000 | n/a | -0.004 ± 0.006 | -0.002 ± 0.003 | 0.251 ± 0.004 | 57.400 ± 0.480 | n/a | n/a |
| random | ecosystem | clustered_food | 1.211 ± 0.000 | n/a | -0.004 ± 0.006 | -0.002 ± 0.003 | 0.251 ± 0.004 | 57.400 ± 0.480 | n/a | n/a |
| local-heuristic | foraging | dense_resources | 0.626 ± 0.247 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | foraging | clustered_food | 0.281 ± 0.054 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | ecosystem | dense_resources | 0.498 ± 0.098 | 0.477 ± 0.099 | -0.057 ± 0.012 | 0.028 ± 0.006 | 0.000 ± 0.000 | 1.600 ± 0.367 | n/a | n/a |
| local-heuristic | ecosystem | clustered_food | 0.292 ± 0.067 | 0.225 ± 0.046 | -0.069 ± 0.009 | 0.040 ± 0.007 | 0.001 ± 0.000 | 3.900 ± 1.216 | n/a | n/a |
| selected-ff | foraging | dense_resources | 1.064 ± 0.888 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | foraging | clustered_food | 1.867 ± 0.864 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| selected-ff | ecosystem | dense_resources | 0.479 ± 0.270 | 0.687 ± 0.261 | -0.028 ± 0.010 | 0.096 ± 0.007 | 0.000 ± 0.000 | 1.100 ± 0.480 | n/a | n/a |
| selected-ff | ecosystem | clustered_food | 1.784 ± 0.815 | 0.728 ± 0.441 | -0.027 ± 0.009 | 0.086 ± 0.011 | 0.000 ± 0.000 | 1.000 ± 0.877 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | foraging | dense_resources | 9.800 ± 2.867 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | clustered_food | 21.200 ± 4.036 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | dense_resources | 10.800 ± 2.093 | 3.000 ± 0.620 | -0.125 ± 0.026 | 0.950 ± 0.098 |
| local-heuristic | ecosystem | clustered_food | 16.800 ± 2.998 | 7.000 ± 2.056 | -0.292 ± 0.086 | 0.917 ± 0.127 |
| selected-ff | foraging | dense_resources | 3.600 ± 1.592 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | foraging | clustered_food | 1.000 ± 1.074 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| selected-ff | ecosystem | dense_resources | 7.600 ± 3.372 | 2.000 ± 0.620 | -0.083 ± 0.026 | 0.950 ± 0.098 |
| selected-ff | ecosystem | clustered_food | 0.800 ± 0.733 | 1.800 ± 1.440 | -0.075 ± 0.060 | 0.760 ± 0.380 |
