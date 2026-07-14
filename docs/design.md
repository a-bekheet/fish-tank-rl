# Fish Tank RL ecosystem — version one specification

## Research goal

Train and evaluate minimal 3D prey and predator agents whose foraging, pursuit,
evasion, energy management, and attack timing improve measurably over random and
hand-authored baselines. Policies must generalize across seeds, population counts,
and food distributions. Behavior must be measurable and deterministically replayable.

## Architecture

- **Python/NumPy** is authoritative for physics, observations, rewards, episode
  state, and deterministic replay.
- **PyTorch** owns shared policies, rollout collection, PPO optimization,
  recurrent state, centralized critics, and checkpoints.
- **Browser/Three.js** only renders live frames or recorded trajectories and
  provides inspection, graphs, cameras, and policy comparison.
- Training is headless and supports parallel environments faster than real time.
- Training never depends on a renderer or DOM.

## Default ecosystem

| Item | Default |
|---|---:|
| World | 100 × 100 × 100 units |
| Prey | 24 |
| Predators | 4 |
| Food | 80 |
| Maximum food | 120 |
| Boundary | Reflective |
| Physics rate | 60 Hz |

Populations, physical parameters, resource distributions, seeds, and noise are
configuration, not hard-coded scenario assumptions.

## Control and motion

- Prey action: `[thrust, yaw, pitch]`, each normalized to `[-1, 1]`.
- Predator action: `[thrust, yaw, pitch, attack]`; attack is active above a
  configurable threshold.
- Thrust applies forward acceleration. Yaw and pitch change orientation.
- Velocity evolves through acceleration, drag, and inertia; it is never assigned
  directly by a policy. Roll is visual-only and derived from turning.
- Metabolic energy cost includes baseline, velocity squared, acceleration squared,
  and predator attack cost.
- Energy reaching zero permanently kills a fish for the current training episode.

## Perception

Observations are egocentric and never include absolute world coordinates.

- Forward vision cone: 140° horizontal, 100° vertical.
- Short spherical proximity sensor: roughly 1–2 body lengths.
- Configurable range per fish type.
- Fixed nearest slots: 8 food, 6 prey, and 4 predators.
- Missing slots are zero-padded with an explicit visibility mask.

Each perceived entity includes local relative position, relative velocity,
normalized distance, bearing, elevation, type, relative size, attack-range flag,
proximity flag, and visibility mask. Self state includes local velocity, angular
velocity, energy, maximum speed, current thrust, attack cooldown, and normalized
distances to all six boundaries.

## Food

- Food drifts slowly under a seeded stochastic current.
- Initial placement and every respawn use a configurable seeded spatial
  distribution: uniform, clustered, or biased toward deeper water.
- Food is consumed on contact when collision radii overlap.
- Standard episodic training immediately replaces consumed or expired food.
- Optional ecology mode instead leaves those slots vacant and continuously adds
  food at a configurable items-per-second rate until fixed capacity is reached.
  Spawn credit is not banked while saturated, so consumption creates a real,
  rate-limited resource vacancy.
- Initial food count is 80 and capacity is 120.
- Prey receive potential-based shaping for progress toward their nearest visible
  food. The potential is zero when food is unseen, increases as distance closes,
  and is differenced between steps so circling in place cannot accumulate reward.

## Predation

An attack succeeds only when a live prey fish is within capture radius, inside the
predator's forward attack cone, the attack output exceeds threshold, and cooldown
is zero. Attacking costs energy and starts cooldown whether or not it succeeds.
Captured prey restore predator energy. Deliberate attack timing is part of the task.
Potential-difference curriculum rewards provide dense pursuit progress for
predators and evasion progress for prey; capture, survival, and attack outcomes
remain the evaluation metrics.

## Episodes and curriculum

Fish do not respawn during standard training episodes. An episode ends at maximum
steps, when all prey die, or when all predators die in a predator-enabled scenario.
An explicitly separate continuous viewer mode may respawn fish after a delay.

## Optional continuous ecology

Long-running simulations can enable deterministic ecological dynamics without
changing the default episodic RL task:

- Prey accumulate one meal reserve for each food contact. Once a configurable
  threshold and parent-energy requirement are met, the parent can produce an
  offspring in the first inactive prey slot.
- Predators similarly accumulate capture reserves and reproduce after enough
  successful captures.
- Reproduction deducts a configurable parent energy cost. Offspring begin with a
  configurable fraction of maximum energy, zero velocity/action/reward/reserve,
  and a seeded orientation and bounded position jitter near their parent.
- Capacity is strict. A blocked birth spends neither reserve nor energy.
- A slot killed during a step cannot be reused until a later step, preserving the
  death mask required by PPO and preventing recurrent-state identity leakage.
- Births themselves add no reward. Learned incentives still come from food,
  survival, capture, and energy consequences.

All offspring continue to use their species' shared policy; network weights are
never genes. An optional, separately gated morphology experiment lets offspring
inherit max-speed, body-radius, and vision-range multipliers from their parent.
Independent seeded Gaussian mutation is clipped to configured bounds. Founders
start at 1.0, and disabling mutation produces exact inheritance. This permits
evolutionary population studies without multiplying policy networks or changing
the fixed-capacity state layout.

1. Prey-only shared-policy PPO learns foraging and energy management.
2. Predators are introduced for simultaneous shared-policy training.
3. A centralized critic is added while actors retain local observations.
4. GRU policies are evaluated if memory improves results.

## Version-one evidence

- Compare random, heuristic, feed-forward PPO, and recurrent PPO.
- Compare training with/without predators and observation noise.
- Evaluate unseen seeds, populations, food counts, and distributions.
- Prey metrics: consumption efficiency, energy, evasion response, survival, and
  blind-spot exploitation.
- Predator metrics: captures, interception, attack precision, pursuit energy, and
  transfer to unseen prey policies.
- Ecosystem metrics: population curves, collapse time, stability across seeds,
  training curves, deterministic checkpoint replay, and parallel throughput.
- Viewer inspection exposes observations, actions, energy, rewards, and recurrent state.

## Implementation invariants

1. Randomness is seeded and state is serializable.
2. State is stored in fixed-capacity arrays, not per-entity Python or Three.js objects.
3. Observations and actions have stable documented shapes.
4. Dead-agent masks prevent invalid policy or reward contributions.
5. A stable slot cannot represent a death and a newborn in the same transition.
6. Rendering uses a constant number of draw calls for points and tails.
7. Viewer frames are snapshots; they can never mutate authoritative training state.
