# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | ecosystem | slower_reproduction | uniform | 0.000 | 0.400 ± 0.784 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | slower_reproduction | uniform | 0.000 | 27.800 ± 5.794 | 5.800 ± 1.143 | 0.267 ± 0.286 | 0.170 ± 0.151 | 1.000 ± 0.000 |
| selected-ff | ecosystem | slower_reproduction | uniform | 0.000 | 26.800 ± 4.857 | 11.000 ± 1.386 | 0.542 ± 0.058 | 0.573 ± 0.139 | 0.907 ± 0.050 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ecosystem | slower_reproduction | 2.117 ± 0.000 | n/a | -0.000 ± 0.002 | -0.001 ± 0.003 | 0.252 ± 0.003 | 57.291 ± 0.128 | n/a | 35.000 ± 0.242 |
| local-heuristic | ecosystem | slower_reproduction | 0.851 ± 0.123 | 0.914 ± 0.190 | -0.070 ± 0.012 | 0.016 ± 0.005 | 0.000 ± 0.000 | 0.765 ± 0.139 | 169.450 ± 0.000 | 125.500 ± 36.717 |
| selected-ff | ecosystem | slower_reproduction | 0.483 ± 0.065 | 0.626 ± 0.041 | -0.032 ± 0.005 | 0.089 ± 0.007 | 0.000 ± 0.000 | 1.077 ± 0.113 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | ecosystem | slower_reproduction | 27.400 ± 6.399 | 5.800 ± 1.143 | -0.733 ± 0.286 | 1.000 ± 0.000 |
| selected-ff | ecosystem | slower_reproduction | 26.400 ± 5.281 | 11.000 ± 1.386 | -0.458 ± 0.058 | 0.907 ± 0.050 |
