# Version-one generalization matrix

This matrix evaluates three decentralized policy pairs on five matched unseen
seeds per cell for 30 simulated seconds:

- `random`: seeded random actions;
- `local-heuristic`: a non-learning reference that uses only encoded local
  observations;
- `selected-ff`: the learned prey checkpoint
  `foraging-v1-shaped/prey-update-000040.pt` paired with the locally cloned and
  PPO-refined predator `predator-local-ppo-v1/predator-update-000005.pt`.

It covers both curriculum stages and all eight requested distribution shifts.
Raw episodes, confidence intervals, paired comparisons, population curves, and
behavior diagnostics are split into four independently executed report groups:

- [default and sparse resources](01-core/experiments.md)
- [dense resources and clustered food](02-resource-shape/experiments.md)
- [depth-biased food and low population](03-depth-low-pop/experiments.md)
- [high population and observation noise](04-high-pop-noise/experiments.md)

## Learned ecosystem results

| Scenario | Food consumed | Captures | Predator survival | Capture improvement over random (95% CI) |
|---|---:|---:|---:|---:|
| Default | 7.6 | 0.8 | 1.00 | 0.80 [-0.34, 1.94] |
| Sparse resources | 6.8 | 1.8 | 1.00 | 1.80 [0.36, 3.24] |
| Dense resources | 7.8 | 2.0 | 1.00 | 2.00 [1.38, 2.62] |
| Clustered food | 1.4 | 1.8 | 1.00 | 1.80 [0.36, 3.24] |
| Depth-biased food | 7.4 | 2.4 | 1.00 | 2.40 [1.40, 3.40] |
| Low population | 4.4 | 0.8 | 1.00 | 0.80 [0.07, 1.53] |
| High population | 13.2 | 3.8 | 1.00 | 3.80 [1.37, 6.23] |
| Observation noise | 5.4 | 2.0 | 1.00 | 2.00 [0.61, 3.39] |

The short default cell is deliberately not used as the main default-world
significance claim. The separate 20-seed, 60-second selection evaluation in
`reports/predator-local-bc-v1` found captures in 18/20 episodes for the cloned
network (mean 2.35, approximate t-based 95% CI 1.80 to 2.90), versus zero in
20/20 matched random episodes. The five-update PPO refinement had a matched
mean of 2.45 captures; its 0.10-capture difference from cloning alone was not
resolved by the sample (95% CI -0.92 to 1.12), so it should be described as
performance-preserving refinement rather than a proven improvement.

These are evaluation-seed confidence intervals for one trained checkpoint, not
confidence across independent training runs.
