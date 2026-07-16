# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---:|---:|---:|---:|---:|---:|
| random | foraging | default | 0.000 | 0.333 ± 0.653 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| heuristic | foraging | default | 0.000 | 7.667 ± 0.653 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| checkpoint | foraging | default | 0.000 | 6.333 ± 1.729 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |

## Paired improvements over random

Positive values favor the candidate policy. Each difference uses the same seed.

| Policy | Stage | Scenario | Δ food | Δ captures | Δ prey survival | Δ attack precision |
|---|---|---|---:|---:|---:|---:|
| heuristic | foraging | default | 7.333 ± 0.653 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| checkpoint | foraging | default | 6.000 ± 1.960 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
