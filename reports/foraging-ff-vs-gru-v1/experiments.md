# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| random | foraging | default | uniform | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| heuristic | foraging | default | uniform | 0.000 | 8.200 ± 2.432 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| feed-forward | foraging | default | uniform | 0.000 | 7.000 ± 3.221 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| gru | foraging | default | uniform | 0.000 | 2.400 ± 1.818 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |

## Paired improvements over random

Positive values favor the candidate policy. Each difference uses the same seed.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| heuristic | foraging | default | 8.200 ± 2.432 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| feed-forward | foraging | default | 7.000 ± 3.221 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| gru | foraging | default | 2.400 ± 1.818 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
