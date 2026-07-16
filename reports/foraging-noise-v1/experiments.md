# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | foraging | default | uniform | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | foraging | observation_noise | uniform | 0.030 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | default | uniform | 0.000 | 8.600 ± 1.592 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | observation_noise | uniform | 0.030 | 7.800 ± 2.730 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| ff-clean | foraging | default | uniform | 0.000 | 5.400 ± 2.525 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| ff-clean | foraging | observation_noise | uniform | 0.030 | 6.000 ± 1.753 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| ff-noise | foraging | default | uniform | 0.000 | 5.200 ± 1.999 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| ff-noise | foraging | observation_noise | uniform | 0.030 | 4.200 ± 2.093 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | foraging | default | n/a | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| random | foraging | observation_noise | n/a | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | foraging | default | 0.687 ± 0.118 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| local-heuristic | foraging | observation_noise | 0.866 ± 0.351 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| ff-clean | foraging | default | 0.724 ± 0.399 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| ff-clean | foraging | observation_noise | 0.561 ± 0.214 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| ff-noise | foraging | default | 1.318 ± 0.750 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |
| ff-noise | foraging | observation_noise | 2.129 ± 1.845 | n/a | n/a | n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | foraging | default | 8.600 ± 1.592 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | foraging | observation_noise | 7.800 ± 2.730 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ff-clean | foraging | default | 5.400 ± 2.525 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ff-clean | foraging | observation_noise | 6.000 ± 1.753 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ff-noise | foraging | default | 5.200 ± 1.999 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ff-noise | foraging | observation_noise | 4.200 ± 2.093 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
