# Ecology stability study

This study runs the continuous ecology for 180 simulated seconds over five
matched seeds per cell. Trait mutation is enabled (`std=0.05`, clipped to
`[0.75, 1.25]`). Every episode records one-second population curves, collapse
times, births, food consumption, captures, and energy/behavior diagnostics.

Policies:

- `random`: seeded random control;
- `local-heuristic`: observation-respecting search/forage/hunt control;
- `selected-ff`: learned prey plus the selected locally cloned and PPO-refined
  predator.

Regimes:

- [default ecology](default_ecology/experiments.md): food spawn rate 2/s,
  reproduction reserves 4 meals / 2 captures;
- [resource limited](resource_limited/experiments.md): food spawn rate 1/s,
  reserves 4 / 2;
- [slower reproduction](slower_reproduction/experiments.md): food spawn rate
  2/s, reserves 8 / 4.

## Mean outcomes

| Regime | Policy | Food eaten | Captures | Prey births | Predator births | Final food | Final prey | Final predators | Prey collapses | Predator collapses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | Local heuristic | 30.8 | 8.0 | 1.0 | 2.4 | 108.2 | 7.0 | 0.4 | 1/5 | 3/5 |
| Default | Learned | 26.0 | 10.2 | 2.0 | 3.6 | 118.4 | 15.8 | 1.4 | 0/5 | 2/5 |
| Resource limited | Local heuristic | 19.4 | 10.8 | 0.2 | 3.6 | 55.4 | 6.6 | 3.6 | 3/5 | 2/5 |
| Resource limited | Learned | 30.8 | 15.2 | 1.4 | 5.2 | 72.6 | 10.2 | 5.6 | 0/5 | 0/5 |
| Slower reproduction | Local heuristic | 27.8 | 5.8 | 0.0 | 0.4 | 105.6 | 6.4 | 0.8 | 1/5 | 2/5 |
| Slower reproduction | Learned | 26.8 | 11.0 | 0.0 | 1.6 | 119.0 | 13.0 | 3.2 | 0/5 | 0/5 |

The experiment demonstrates rate-limited saturation, nutrition-funded births,
bounded heritable morphology, and sensitivity to resource/reproduction
settings. It does **not** establish a stable equilibrium: the default regime
still loses all predators in two learned-policy seeds and three heuristic
seeds. The resource-limited and slower-reproduction learned cells avoided total
population collapse in these five seeds, but longer runs and independent
training seeds are required before making equilibrium or evolutionary-selection
claims.

Random predators starved in all cells, ending those episodes early under the
standard termination rule. Their final prey counts therefore should not be
interpreted as long-horizon ecological stability.
