# Fish Tank RL — first research report

**Evidence date:** 2026-07-16  
**Environment:** continuous 3D cube, 60 Hz physics, local decentralized actors  
**Default ecosystem:** 24 prey, 4 predators, 80 food, world size 100

## Research questions

1. Can shared-policy PPO prey learn three-dimensional foraging?
2. Can a predator using only local observations learn search, pursuit, and timed
   attacks in the default sparse arena?
3. Does a GRU help at the first matched sample budget?
4. Does observation-noise training improve robustness?
5. Does training prey with predators improve survival/evasion?
6. Do learned policies transfer across resource layouts, population counts, and
   observation noise?
7. Can rate-limited food, reproduction, and heritable morphology sustain a
   continuous ecosystem?

## Methods

Actors receive no absolute positions. Observations contain egocentric self state,
a 140°×100° forward cone, short spherical proximity sensing, fixed masked slots
for 8 food/6 prey/4 predators, and relative kinematics/type/size/range flags.
Prey actions are continuous thrust/yaw/pitch; predators add an explicit thresholded
attack with cone, radius, energy cost, and cooldown.

Training uses a custom PyTorch PPO implementation with one shared actor per
species and a compact centralized critic during training. Feed-forward policies
use 128×128 prey networks and 256×256 predators. The recurrent prey uses a
128-unit encoder and GRU. The selected predator curriculum is actor-visible
behavioral cloning followed by five PPO updates against a frozen prey policy.

All reported evaluation actions are deterministic. Evaluation seeds are matched
within each comparison. Confidence intervals measure evaluation-seed variation;
unless explicitly stated, each learned row is one training run and therefore
does not measure independent optimizer/training-seed variance.

## Results

### Feed-forward and recurrent foraging

Five 30-second default foraging seeds at a matched 40,960-environment-step
training budget:

| Policy | Mean food | 95% CI |
|---|---:|---:|
| Random | 0.0 | [0.00, 0.00] |
| Actor-visible heuristic | 8.2 | [5.77, 10.63] |
| Feed-forward PPO | 7.0 | [3.78, 10.22] |
| GRU PPO | 2.4 | [0.58, 4.22] |

Both learned policies beat random at this budget, but the GRU is clearly weaker
than the feed-forward prey. Memory is therefore implemented and trainable, but
not justified by this result. Raw report: [FF versus GRU](foraging-ff-vs-gru-v1/experiments.md).

### Default-world predator learning

The corrected teacher is strictly observation-respecting and actively searches
when prey are invisible. Over 20 unseen 60-second default-world seeds:

| Predator | Mean captures | Capture episodes | Attack precision | Predator survival |
|---|---:|---:|---:|---:|
| Random | 0.00 | 0/20 | 0.000 | 0.00 |
| Local heuristic | 5.25 | 20/20 | 0.982 | 1.00 |
| Local clone | 2.35 | 18/20 | 0.863 | 1.00 |
| Clone + PPO update 5 | 2.45 | 18/20 | 0.875 | 1.00 |

The clone's approximate t-based 95% capture interval is [1.80, 2.90], excluding
random's zero. It issues only 0.625 eligible attacks per predator-minute and has
positive closing progress, so success is not attack spam. PPO update 5 preserved
performance, but the paired improvement over cloning alone was only +0.10
captures, 95% CI [-0.92, 1.12]. Later PPO updates attacked too rarely and
regressed. Raw data: [clone](predator-local-bc-v1/default100-checkpoint.json),
[random](predator-local-bc-v1/default100-random.json),
[teacher](predator-local-bc-v1/default100-local.json), and
[PPO update 5](predator-local-ppo-v1/default100-update5-selection.json).

### Clean versus observation-noise training

One clean and one noise-trained feed-forward prey were evaluated on five clean
and noisy 30-second seeds. Training noise standard deviation was 0.03.

| Training | Clean-eval food | Noisy-eval food | Noisy energy / food |
|---|---:|---:|---:|
| Clean | 5.4 | 6.0 | 0.56 |
| Noise 0.03 | 5.2 | 4.2 | 2.13 |

Noise training did not improve robustness at this budget and substantially
worsened energy efficiency. This is a negative result, not a tuned claim about
all noise schedules. Raw report: [noise ablation](foraging-noise-v1/experiments.md).

### Prey trained with versus without predators

The same selected predator was paired with prey trained only for foraging and
prey trained in the ecosystem. Five matched 30-second seeds were evaluated in
four scenarios.

| Scenario | Foraging-trained: food / survival | Predator-trained: food / survival |
|---|---:|---:|
| Default | 6.8 / 0.900 | 11.2 / 0.933 |
| Low population | 1.2 / 0.900 | 4.4 / 0.933 |
| High population | 9.2 / 0.908 | 19.6 / 0.854 |
| Observation noise | 4.6 / 0.917 | 11.6 / 0.917 |

Predator-exposed training improved food consumption in every cell; paired food
intervals exclude zero. It did **not** produce a resolved survival or
detection-conditioned evasion improvement. At high population it ate more but
was also captured more often. Raw report:
[predator-exposure ablation](prey-predator-ablation-v1/experiments.md).

### Actor-visible prey evasion curriculum

Because range change alone penalizes prey whenever a faster predator closes,
evaluation also measures escape alignment (velocity cosine toward the direction
away from the detected predator) and the fraction of living-prey transitions in
which a predator remains visible. A prey clone trained from 356,270 local-teacher
samples was compared against both PPO prey while holding the predator fixed:

| Prey | Predator-visible fraction | Escape alignment | Survival fraction | Mean survival (s) |
|---|---:|---:|---:|---:|
| Foraging PPO | 0.208 | -0.345 | 0.825 | 54.09 |
| Ecosystem PPO | 0.173 | -0.353 | 0.875 | 55.30 |
| Local prey clone | **0.057** | **-0.135** | 0.867 | **56.12** |

The clone does not maintain positive range progress while the predator remains
visible, but it turns away much more strongly and breaks visual contact roughly
three to four times as often. On the same five seeds, its paired escape-alignment
improvement over foraging PPO was +0.210, 95% CI [0.155, 0.264]. This is evidence
of a learned response to predator observations and blind-spot creation, though
not a statistically resolved survival-fraction improvement. Raw report:
[prey evasion](prey-evasion-v1/experiments.md).

Five subsequent PPO updates did not improve the clone: food fell from 17.0 to
9.6, predator-visible exposure rose from 0.057 to 0.082, and escape alignment
worsened from -0.135 to -0.195. Mean survival time rose only 0.40 seconds while
survival fraction slightly fell. The clone is therefore retained without PPO
refinement. Raw report: [evasion PPO continuation](prey-evasion-ppo-v1/experiments.md).

### Generalization

The selected learned pair, random, and local heuristic were evaluated over both
curriculum stages, five seeds, and eight scenarios (240 episodes total). Learned
ecosystem captures were:

| Default | Sparse | Dense | Clustered | Depth-biased | Low pop. | High pop. | Noise |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8 | 1.8 | 2.0 | 1.8 | 2.4 | 0.8 | 3.8 | 2.0 |

The paired capture interval versus random was positive in seven of eight short
cells; the 30-second default interval crossed zero, while the longer 20-seed
default experiment above establishes default success. The learned predator had
100% survival in every matrix cell. Full tables, behavior diagnostics, and raw
episodes: [generalization matrix](version-one-generalization/README.md).

### Continuous ecology and mutation

Food spawns gradually toward capacity; prey reproduction spends meal reserves
and energy, predators spend capture reserves and energy. Offspring inherit
speed, radius, and vision multipliers with optional seeded bounded Gaussian
mutation. Neural policy weights remain shared and are never mutated.

Across five 180-second seeds, learned policies avoided both total prey and total
predator collapse in all resource-limited and slower-reproduction runs. The
default regime still lost all predators in 2/5 seeds. This demonstrates the
mechanics and parameter sensitivity, not a stable equilibrium or evolutionary
selection. Full population curves: [ecology study](ecology-stability/README.md).

## Qualitative and deterministic evidence

`replays/selected-v1-seed14001.npz` contains a 3,600-step learned-policy default
episode with 11 food consumptions, 3 captures, one failed attack, and all four
predators alive. Re-execution reproduces every action outcome and viewer frame
exactly. The browser viewer can rotate/zoom the cube, scrub this replay, inspect
an agent's observation/action/reward/energy/cooldown/GRU state/traits, and plot
population and reward histories.

## Conclusions

- Feed-forward PPO learns useful 3D foraging at the first curriculum budget.
- A decentralized local teacher fixes the sparse predator-learning problem;
  the clone captures reliably above random in the actual default tank.
- GRU and observation-noise training are not improvements at the tested budget.
- Predator exposure improves prey foraging but has not yet demonstrated learned
  PPO evasion or survival gains. A local-observation prey clone does learn to
  turn away and break predator visibility, while survival-fraction gains remain
  unresolved.
- The selected pair transfers across every requested evaluation shift, though
  several short-cell intervals remain broad.
- Continuous ecology and morphology mutation work, but default ecological
  equilibrium and lineage selection remain open research problems.

## Reproducibility limitations and next experiments

The largest limitation is one training run per learned configuration. The next
report should repeat clean FF, noisy FF, GRU, predator-free prey, predator-exposed
prey, and the local predator curriculum with at least three independent training
seeds. Longer ecology runs should track lineage-level reproductive success and
trait distributions. A centralized-versus-local critic ablation is also still
needed before attributing benefit to centralized training rather than merely
demonstrating its implementation.
