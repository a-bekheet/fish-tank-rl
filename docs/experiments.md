# Experiment matrix

The experiment runner evaluates policies with matched seeds across curriculum
stages and generalization scenarios. It writes raw per-episode observations,
aggregate sample statistics, paired improvements over random, and Markdown tables.

```bash
fish-tank-experiments \
  --policies random,heuristic,feed-forward,gru \
  --stages foraging,ecosystem \
  --scenarios default,sparse_resources,dense_resources,clustered_food,depth_biased_food,low_population,high_population,observation_noise \
  --seeds 101,102,103,104,105 \
  --checkpoint feed-forward=checkpoints/ff-prey.pt,checkpoints/ff-predator.pt \
  --checkpoint gru=checkpoints/gru-prey.pt,checkpoints/gru-predator.pt \
  --output-directory reports/run-001
```

`experiments.json` is the machine-readable source of truth. Each metric contains
the mean, sample standard deviation, normal 95% confidence interval, and sample
count. `experiments.md` contains primary tables and paired, same-seed differences
from the random baseline. A one-seed run is useful only as a pipeline smoke test;
its confidence interval has zero width and is not research evidence.

Checkpoint architecture is detected from its metadata. Feed-forward and GRU
policies may be mixed between species, and named pairs are evaluated on identical
seeds. Evaluation uses deterministic mean actions and local actor observations,
preserving decentralized execution even when training used a centralized critic.
GRU state is independent per stable agent slot and is cleared on death. Ecosystem
checkpoint evaluation requires both policy files; foraging requires only prey.

## Behavior metric definitions

Behavior diagnostics are accumulated by the evaluation runner from simulation
state and policy actions. They do not use shaped rewards, so changing reward
coefficients cannot directly improve these measurements.

- `prey_energy_spent` and `predator_energy_spent` are the configured baseline,
  speed-squared, acceleration-squared, and (for predators) eligible-attack
  charges summed over the episode. The corresponding per-food and per-capture
  ratios are `null` when no event occurred.
- `mean_prey_evasion_progress` is the signed change in distance, in metres, from
  a prey fish to the same predator it detected before a transition. Both must
  remain alive through the transition. Positive values mean increasing
  separation.
- `mean_prey_escape_alignment` is the cosine between a moving prey fish's world
  velocity and the direction directly away from the same detected predator.
  Positive values show active motion away even when a faster predator still
  closes the range; zero is lateral motion and negative is motion toward it.
  Stationary transitions are excluded and the companion transition count makes
  the denominator explicit.
- `prey_predator_detection_fraction` divides valid prey-to-predator detection
  transitions by all living-prey transitions. Lower exposure can indicate that
  prey turn to break the cone or avoid predators, but it is interpreted together
  with survival because dying early also ends future exposure.
- `mean_predator_closing_progress` is the negative signed distance change to the
  same detected prey target under the same validity rule. Positive values mean
  closing distance. This measures pursuit progress, not interception strategy;
  the report deliberately makes no interception or blind-spot claim from it.
- `predator_attack_command_fraction` is the fraction of living predator-agent
  steps whose attack output exceeds the threshold, including commands issued
  during cooldown. `predator_attack_attempts_per_minute` includes only attacks
  accepted after cooldown and normalizes by aggregate living-predator time.
- `prey_collapse_seconds` and `predator_collapse_seconds` record the first time
  the corresponding living population reaches zero. They are `null` if it does
  not collapse (or predators are disabled). Each raw episode also includes a
  `population_curve`, sampled initially, once per simulated second, and at the
  final transition, containing food, prey, and predator counts.

Optional metrics omit missing episodes from confidence summaries. Paired
comparisons include only seeds for which both policies have a defined value, and
the statistic's `samples` field makes that denominator explicit.

Use [research-report-template.md](research-report-template.md) to document the
hypothesis, controls, qualitative replay evidence, limitations, and exact commands.
