# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | ecosystem | default_ecology | uniform | 0.000 | 0.400 ± 0.784 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | default_ecology | uniform | 0.000 | 30.800 ± 6.363 | 8.000 ± 4.339 | 0.279 ± 0.249 | 0.051 ± 0.062 | 0.936 ± 0.058 |
| selected-ff | ecosystem | default_ecology | uniform | 0.000 | 26.000 ± 9.003 | 10.200 ± 5.827 | 0.597 ± 0.254 | 0.165 ± 0.157 | 0.868 ± 0.085 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ecosystem | default_ecology | 2.117 ± 0.000 | n/a | -0.000 ± 0.002 | -0.001 ± 0.003 | 0.252 ± 0.003 | 57.291 ± 0.128 | n/a | 35.000 ± 0.242 |
| local-heuristic | ecosystem | default_ecology | 0.727 ± 0.088 | 1.139 ± 0.596 | -0.068 ± 0.012 | 0.015 ± 0.007 | 0.000 ± 0.000 | 0.798 ± 0.323 | 169.967 ± 0.000 | 139.978 ± 31.275 |
| selected-ff | ecosystem | default_ecology | 0.525 ± 0.165 | 0.836 ± 0.168 | -0.028 ± 0.007 | 0.092 ± 0.006 | 0.000 ± 0.000 | 0.882 ± 0.231 | n/a | 157.742 ± 20.629 |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | ecosystem | default_ecology | 30.400 ± 5.964 | 8.000 ± 4.339 | -0.721 ± 0.249 | 0.936 ± 0.058 |
| selected-ff | ecosystem | default_ecology | 25.600 ± 9.733 | 10.200 ± 5.827 | -0.403 ± 0.254 | 0.868 ± 0.085 |
