# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | ecosystem | default | uniform | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | low_population | uniform | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | high_population | uniform | 0.000 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| random | ecosystem | observation_noise | uniform | 0.030 | 0.200 ± 0.392 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| local-heuristic | ecosystem | default | uniform | 0.000 | 8.600 ± 2.018 | 4.400 ± 2.600 | 0.817 ± 0.108 | 1.000 ± 0.000 | 0.756 ± 0.380 |
| local-heuristic | ecosystem | low_population | uniform | 0.000 | 6.200 ± 1.568 | 1.400 ± 0.999 | 0.883 ± 0.083 | 1.000 ± 0.000 | 0.800 ± 0.392 |
| local-heuristic | ecosystem | high_population | uniform | 0.000 | 19.400 ± 3.851 | 12.800 ± 2.432 | 0.733 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| local-heuristic | ecosystem | observation_noise | uniform | 0.030 | 8.400 ± 2.018 | 2.800 ± 1.900 | 0.883 ± 0.079 | 1.000 ± 0.000 | 0.767 ± 0.381 |
| prey-foraging-trained | ecosystem | default | uniform | 0.000 | 6.800 ± 1.300 | 2.400 ± 2.018 | 0.900 ± 0.084 | 1.000 ± 0.000 | 0.771 ± 0.382 |
| prey-foraging-trained | ecosystem | low_population | uniform | 0.000 | 1.200 ± 0.733 | 1.200 ± 0.392 | 0.900 ± 0.033 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| prey-foraging-trained | ecosystem | high_population | uniform | 0.000 | 9.200 ± 3.739 | 4.400 ± 3.074 | 0.908 ± 0.064 | 1.000 ± 0.000 | 0.733 ± 0.381 |
| prey-foraging-trained | ecosystem | observation_noise | uniform | 0.030 | 4.600 ± 1.592 | 2.000 ± 1.074 | 0.917 ± 0.045 | 1.000 ± 0.000 | 0.750 ± 0.380 |
| prey-predator-trained | ecosystem | default | uniform | 0.000 | 11.200 ± 1.686 | 1.600 ± 0.999 | 0.933 ± 0.042 | 1.000 ± 0.000 | 0.800 ± 0.392 |
| prey-predator-trained | ecosystem | low_population | uniform | 0.000 | 4.400 ± 2.286 | 0.800 ± 0.392 | 0.933 ± 0.033 | 1.000 ± 0.000 | 0.800 ± 0.392 |
| prey-predator-trained | ecosystem | high_population | uniform | 0.000 | 19.600 ± 2.881 | 7.000 ± 3.770 | 0.854 ± 0.079 | 1.000 ± 0.000 | 0.968 ± 0.039 |
| prey-predator-trained | ecosystem | observation_noise | uniform | 0.030 | 11.600 ± 3.539 | 2.000 ± 1.074 | 0.917 ± 0.045 | 1.000 ± 0.000 | 0.800 ± 0.392 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ecosystem | default | n/a | n/a | -0.000 ± 0.003 | 0.002 ± 0.003 | 0.251 ± 0.002 | 57.100 ± 0.367 | n/a | n/a |
| random | ecosystem | low_population | n/a | n/a | 0.002 ± 0.005 | 0.007 ± 0.009 | 0.255 ± 0.009 | 57.400 ± 0.480 | n/a | n/a |
| random | ecosystem | high_population | 7.279 ± 0.000 | n/a | -0.001 ± 0.003 | 0.001 ± 0.002 | 0.252 ± 0.002 | 57.300 ± 0.240 | n/a | n/a |
| random | ecosystem | observation_noise | 3.644 ± 0.000 | n/a | -0.000 ± 0.003 | 0.002 ± 0.003 | 0.251 ± 0.002 | 57.100 ± 0.367 | n/a | n/a |
| local-heuristic | ecosystem | default | 0.644 ± 0.245 | 0.292 ± 0.114 | -0.074 ± 0.010 | 0.025 ± 0.012 | 0.001 ± 0.000 | 2.400 ± 1.531 | n/a | n/a |
| local-heuristic | ecosystem | low_population | 0.463 ± 0.106 | 0.479 ± 0.215 | -0.088 ± 0.021 | 0.034 ± 0.007 | 0.000 ± 0.000 | 1.400 ± 0.999 | n/a | n/a |
| local-heuristic | ecosystem | high_population | 0.531 ± 0.138 | 0.233 ± 0.036 | -0.078 ± 0.006 | 0.030 ± 0.009 | 0.001 ± 0.000 | 3.200 ± 0.608 | n/a | n/a |
| local-heuristic | ecosystem | observation_noise | 0.683 ± 0.240 | 0.563 ± 0.473 | -0.069 ± 0.012 | 0.028 ± 0.010 | 0.000 ± 0.000 | 1.500 ± 1.074 | n/a | n/a |
| prey-foraging-trained | ecosystem | default | 0.429 ± 0.079 | 0.591 ± 0.384 | -0.035 ± 0.009 | 0.077 ± 0.009 | 0.001 ± 0.001 | 1.400 ± 1.091 | n/a | n/a |
| prey-foraging-trained | ecosystem | low_population | 1.144 ± 0.458 | 0.548 ± 0.115 | -0.047 ± 0.026 | 0.103 ± 0.019 | 0.000 ± 0.000 | 1.200 ± 0.392 | n/a | n/a |
| prey-foraging-trained | ecosystem | high_population | 0.753 ± 0.486 | 0.584 ± 0.393 | -0.028 ± 0.006 | 0.072 ± 0.004 | 0.000 ± 0.000 | 1.150 ± 0.737 | n/a | n/a |
| prey-foraging-trained | ecosystem | observation_noise | 0.733 ± 0.357 | 0.506 ± 0.107 | -0.027 ± 0.005 | 0.085 ± 0.006 | 0.000 ± 0.000 | 1.100 ± 0.650 | n/a | n/a |
| prey-predator-trained | ecosystem | default | 0.330 ± 0.048 | 0.711 ± 0.332 | -0.045 ± 0.009 | 0.077 ± 0.012 | 0.000 ± 0.000 | 0.800 ± 0.500 | n/a | n/a |
| prey-predator-trained | ecosystem | low_population | 0.590 ± 0.301 | 0.605 ± 0.011 | -0.055 ± 0.031 | 0.064 ± 0.009 | 0.000 ± 0.000 | 0.800 ± 0.392 | n/a | n/a |
| prey-predator-trained | ecosystem | high_population | 0.311 ± 0.042 | 0.466 ± 0.211 | -0.038 ± 0.008 | 0.073 ± 0.008 | 0.001 ± 0.000 | 1.850 ± 1.058 | n/a | n/a |
| prey-predator-trained | ecosystem | observation_noise | 0.338 ± 0.088 | 0.514 ± 0.114 | -0.036 ± 0.009 | 0.076 ± 0.012 | 0.000 ± 0.000 | 1.000 ± 0.537 | n/a | n/a |

## Paired improvements over random

Each difference uses the same seed. Direction depends on the metric; for example, higher survival is favorable while lower energy cost is favorable.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| local-heuristic | ecosystem | default | 8.600 ± 2.018 | 4.400 ± 2.600 | -0.183 ± 0.108 | 0.756 ± 0.380 |
| local-heuristic | ecosystem | low_population | 6.200 ± 1.568 | 1.400 ± 0.999 | -0.117 ± 0.083 | 0.800 ± 0.392 |
| local-heuristic | ecosystem | high_population | 19.200 ± 3.790 | 12.800 ± 2.432 | -0.267 ± 0.051 | 1.000 ± 0.000 |
| local-heuristic | ecosystem | observation_noise | 8.200 ± 2.352 | 2.800 ± 1.900 | -0.117 ± 0.079 | 0.767 ± 0.381 |
| prey-foraging-trained | ecosystem | default | 6.800 ± 1.300 | 2.400 ± 2.018 | -0.100 ± 0.084 | 0.771 ± 0.382 |
| prey-foraging-trained | ecosystem | low_population | 1.200 ± 0.733 | 1.200 ± 0.392 | -0.100 ± 0.033 | 1.000 ± 0.000 |
| prey-foraging-trained | ecosystem | high_population | 9.000 ± 3.506 | 4.400 ± 3.074 | -0.092 ± 0.064 | 0.733 ± 0.381 |
| prey-foraging-trained | ecosystem | observation_noise | 4.400 ± 1.592 | 2.000 ± 1.074 | -0.083 ± 0.045 | 0.750 ± 0.380 |
| prey-predator-trained | ecosystem | default | 11.200 ± 1.686 | 1.600 ± 0.999 | -0.067 ± 0.042 | 0.800 ± 0.392 |
| prey-predator-trained | ecosystem | low_population | 4.400 ± 2.286 | 0.800 ± 0.392 | -0.067 ± 0.033 | 0.800 ± 0.392 |
| prey-predator-trained | ecosystem | high_population | 19.400 ± 2.744 | 7.000 ± 3.770 | -0.146 ± 0.079 | 0.968 ± 0.039 |
| prey-predator-trained | ecosystem | observation_noise | 11.400 ± 3.197 | 2.000 ± 1.074 | -0.083 ± 0.045 | 0.800 ± 0.392 |
