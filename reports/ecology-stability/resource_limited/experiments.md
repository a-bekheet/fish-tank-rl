# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | ecosystem | resource_limited | uniform | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | resource_limited | uniform | 0.000 | 19.400 ± 8.691 | 10.800 ± 8.664 | 0.275 ± 0.359 | 0.320 ± 0.299 | 0.944 ± 0.077 |
| selected-ff | ecosystem | resource_limited | uniform | 0.000 | 30.800 ± 9.097 | 15.200 ± 3.582 | 0.399 ± 0.148 | 0.598 ± 0.208 | 0.903 ± 0.050 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ecosystem | resource_limited | 4.236 ± 0.000 | n/a | -0.000 ± 0.002 | -0.001 ± 0.003 | 0.252 ± 0.003 | 57.291 ± 0.128 | n/a | 35.000 ± 0.242 |
| local-heuristic | ecosystem | resource_limited | 1.112 ± 0.387 | 1.064 ± 0.581 | -0.075 ± 0.017 | 0.023 ± 0.016 | 0.000 ± 0.000 | 0.946 ± 0.518 | 135.117 ± 37.824 | 116.067 ± 33.353 |
| selected-ff | ecosystem | resource_limited | 0.441 ± 0.067 | 0.621 ± 0.087 | -0.033 ± 0.005 | 0.087 ± 0.002 | 0.000 ± 0.000 | 1.104 ± 0.185 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | ecosystem | resource_limited | 19.200 ± 8.774 | 10.800 ± 8.664 | -0.725 ± 0.359 | 0.944 ± 0.077 |
| selected-ff | ecosystem | resource_limited | 30.600 ± 8.735 | 15.200 ± 3.582 | -0.601 ± 0.148 | 0.903 ± 0.050 |
