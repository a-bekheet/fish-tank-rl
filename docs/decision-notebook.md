# Fish Tank RL — decision notebook

This is a living engineering and research log. It complements
[`design.md`](design.md): the design document says what version one is, while
this notebook records why choices were made, what evidence supported them, and
when they should be reconsidered.

## How to use this notebook

- Add a dated entry whenever simulation semantics, observations, rewards,
  training, evaluation, or file formats change.
- Record rejected alternatives when they are likely to be suggested again.
- Link decisions to benchmark reports, tests, checkpoints, or replay files.
- Do not rewrite old outcomes after later experiments; add a follow-up entry.
- Treat defaults as hypotheses. Promote them only after multi-seed evidence.

## Decision index

| ID | Decision | Status |
|---|---|---|
| D001 | Separate authoritative Python simulation from browser rendering | Accepted |
| D002 | Use a data-oriented fixed-capacity environment | Accepted |
| D003 | Use 24 prey, 4 predators, and 80 food by default | Provisional default |
| D004 | Use inertial thrust/yaw/pitch control | Accepted |
| D005 | Use cone vision plus short spherical proximity | Accepted |
| D006 | Use egocentric fixed-slot observations | Accepted |
| D007 | Make food drift and consume it on contact | Accepted |
| D008 | Require a deliberate predator attack action | Accepted |
| D009 | Use finite episodes without fish respawn | Accepted |
| D010 | Train shared prey and predator policies with PPO | Accepted |
| D011 | Use centralized training and decentralized execution | Accepted |
| D012 | Train through a foraging-to-ecosystem curriculum | Accepted |
| D013 | Keep deterministic versioned trajectory replays | Accepted |
| D014 | Compare learned policies against random and heuristic baselines | Accepted |
| D015 | Add potential-difference food-approach shaping | Active experiment |
| D016 | Add potential-difference pursuit and evasion shaping | Active experiment |
| D017 | Pretrain predators against frozen prey in a smaller arena | Active experiment |
| D018 | Warm-start sparse predator attacks with behavioral cloning | Active experiment |

## D001 — Python is authoritative; the browser is an observer

**Decision:** Physics, state, observations, rewards, episode control, and
training live in Python. Three.js receives read-only live or replay frames.

**Why:** PyTorch rollout collection should not depend on a renderer, browser
timing, or WebSockets. This enables headless execution, parallel environments,
reproducibility, and faster-than-real-time training. The browser remains useful
for qualitative debugging without becoming a second source of truth.

**Rejected alternative:** Browser-only JavaScript simulation and learning. It
would simplify live rendering but make PyTorch integration, parallel rollout
collection, and deterministic research workflows substantially harder.

**Revisit if:** A future GPU-native simulator replaces NumPy and offers a stable
frame protocol. The browser should still remain non-authoritative.

## D002 — Fixed-capacity, data-oriented state

**Decision:** Store prey, predators, food, observations, actions, rewards, and
masks in contiguous NumPy arrays with configurable maximum capacities.

**Why:** Hundreds of Python or Three.js entity objects would add allocation,
garbage-collection, and dispatch overhead. Fixed shapes also compose naturally
with shared neural networks and vectorized rollout buffers.

**Evidence:** The default 108-entity environment benchmarks around 300–337
steps/second on the development machine. A 232-entity scenario benchmarks around
76 steps/second, or approximately 1.26× real time at 60 Hz.

**Tradeoff:** Fixed arrays reserve unused memory and require alive masks. Dense
slot IDs are stable within an episode but are not globally unique identifiers.

## D003 — Default population is 24 prey, 4 predators, 80 food

**Decision:** Default to 24 prey, 4 predators, and 80 food particles, with food
capacity 120.

**Why:** The ratio gives predators multiple targets without making prey collapse
immediately, keeps the viewer readable, and leaves performance margin for training.

**Status:** This is a scenario default, not a scientific conclusion. Evaluation
must include lower/higher populations and sparse/dense resource distributions.

## D004 — Continuous inertial controls

**Decision:** Prey act with `[thrust, yaw, pitch]`; predators add `attack`. Values
are bounded to `[-1, 1]`. Actions change acceleration and orientation rather than
assigning velocity directly.

**Why:** Inertia makes interception, braking, energy management, and attack timing
meaningful. Omitting roll keeps the learning problem smaller; visual roll can be
derived from turning later.

**Important correction:** An early implementation realigned orientation to
velocity every tick, partially erasing yaw/pitch commands. Regression tests now
ensure orientation is changed by wall reflection only when a collision occurs.

## D005 — Cone vision plus proximity sensing

**Decision:** Use 140° horizontal and 100° vertical forward vision plus a short
spherical sensor roughly one to two body lengths wide.

**Why:** Blind spots create meaningful orientation, evasion, and interception
strategies. The proximity sensor prevents implausible total ignorance of entities
touching or immediately behind a fish.

**Tradeoff:** Cone tests and nearest-entity selection are a major CPU hot path.
They were vectorized, improving default throughput by roughly 37%.

## D006 — Egocentric fixed-slot observations

**Decision:** Each fish sees local relative position/velocity, distance, bearing,
elevation, type, relative size, attack/proximity flags, and visibility masks for
up to 8 food, 6 prey, and 4 predators. Self features include local velocity,
angular velocity, energy, speed capability, thrust, cooldown, and local boundary
distances. Missing slots are zero-padded.

**Why:** Egocentric observations transfer across arena positions and sizes.
Fixed slots keep policy input shapes stable while retaining the closest strategic
entities. Explicit masks distinguish missing entries from real zeros.

**Important corrections:**

- The first local basis inverted the up axis; tests now require positive pitch
  and positive local elevation to agree.
- Observation noise initially corrupted masks and type bits; it now affects only
  continuous values in visible entries.
- Boundary observations are local ray distances, not disguised absolute position.

## D007 — Drifting contact-consumed food

**Decision:** Food follows a small seeded stochastic drift, is consumed when
collision radii overlap, and respawns after consumption or expiration.

**Why:** Drift produces a 3D pursuit problem without adding plant growth or an
explicit eat action. Contact consumption keeps control focused on navigation and
energy tradeoffs.

**Deferred:** Biological food growth and resource-population dynamics.

## D008 — Predators use an explicit attack action

**Decision:** A capture requires range, forward attack cone, active attack output,
and zero cooldown. Every committed attack costs energy and begins cooldown.

**Why:** This distinguishes deliberate capture from accidental collision and
makes timing measurable. Failed attacks provide a clear precision metric and can
be penalized without distorting movement.

## D009 — Fish deaths persist until episode reset

**Decision:** Starved or captured fish do not respawn during standard training.
Food remains renewable. Episodes end at maximum steps, all prey dead, or all
predators dead when predators are enabled.

**Why:** Persistent death preserves the consequence of energy and predation, makes
population survival meaningful, and gives PPO correct per-agent terminal events.

**Exception:** The live demonstration server may reset a completed episode. This
continuous-viewer behavior is explicitly separate from training semantics.

## D010 — Custom shared-policy PPO

**Decision:** Use one shared prey policy and one shared predator policy, implemented
directly in PyTorch with clipped objectives, GAE, value clipping, entropy,
gradient clipping, KL stopping, and atomic checkpoints.

**Why:** PPO fits continuous actions, parameter sharing improves sample efficiency,
and a custom implementation exposes research-critical details rather than hiding
them behind a high-level library.

**Implemented variants:** Feed-forward actor-critic and GRU recurrent actor-critic.
The recurrent trainer preserves time-major sequences and resets hidden state on
individual death and episode boundaries.

## D011 — Centralized training, decentralized execution

**Decision:** Actors receive only local observations. Critics additionally receive
compact permutation-invariant aggregate ecosystem features.

**Why:** Privileged population context can stabilize value estimates without
making deployed fish policies depend on global state. Aggregates avoid critic
input size changing with population order or capacity.

**Revisit if:** Full entity-attention critics materially improve performance and
remain computationally affordable.

## D012 — Curriculum before joint predator–prey learning

**Decision:** Train prey-only foraging first, then resume the prey checkpoint in
the full ecosystem while initializing/training a predator policy.

**Why:** Simultaneously learning foraging, evasion, pursuit, attack timing, and
energy management from scratch creates unstable moving targets and extremely
sparse rewards.

**Evidence:** Checkpoint handoff has been exercised through the multiprocessing
trainer; prey and predator updates and separate checkpoints complete correctly.

## D013 — Versioned deterministic replay

**Decision:** Record actions, rewards, alive/death masks, terminals, metrics, and
viewer frames in compressed non-pickle NPZ archives.

**Why:** Replays support exact reproduction, policy demonstrations, reward-exploit
investigation, and browser playback without running training. Avoiding pickle
reduces format and code-execution risk.

**Protocol lesson:** Adding stable viewer IDs initially broke round-trip replay.
IDs are now derived compatibly from stored alive masks and covered by regression
tests before protocol version one is considered stable.

## D014 — Quantitative baselines and matched-seed reports

**Decision:** Compare random, heuristic, feed-forward PPO, and recurrent PPO across
matched seeds, both curriculum stages, observation noise, population shifts, and
resource shifts. Report raw episodes, means, sample standard deviations, 95%
confidence intervals, and paired differences from random.

**Why:** Attractive animations are not evidence of learning. Matched seeds reduce
environment variance and make regressions easier to identify.

## D015 — Potential-difference food-approach shaping

**Date:** 2026-07-16

**Decision:** Add a configurable reward proportional to the change in potential
toward the nearest visible food. Potential is `1 - normalized_distance` for the
nearest visible food and zero when none is visible.

**Why:** The first substantive feed-forward foraging run produced only two food
contacts over 40,960 environment steps. The food reward was too sparse for PPO;
the policy mostly learned the constant survival value.

**Failed-run evidence:** Over three matched 30-second seeds:

| Policy | Mean food consumed | 95% margin |
|---|---:|---:|
| Random | 0.33 | 0.65 |
| Heuristic | 7.67 | 0.65 |
| First PPO checkpoint | 0.67 | 0.65 |

The first checkpoint did not significantly beat random and was far below the
heuristic baseline. Results are stored in
`reports/foraging-v1-40/experiments.{json,md}`.

**Why potential difference:** Reward depends on progress between states rather
than absolute proximity, so remaining still or circling at fixed distance cannot
accumulate it indefinitely. Losing sight of nearby food reverses previously gained
potential. Contact reward remains dominant.

**Guardrails:** A regression test requires approaching food to outscore retreat.
The shaped checkpoint must still be evaluated on actual food consumption; shaping
reward alone is not a success metric.

**Revisit if:** The learned policy exploits cone visibility, oscillates at sensor
boundaries, or fails to improve food consumption across matched seeds. Alternatives
are curriculum-only denser food, supervised behavioral cloning from the heuristic,
or a strictly gamma-adjusted potential formulation.

### D015 follow-up — shaping produced measurable foraging

**Date:** 2026-07-16

After 40 PPO updates and 40,960 environment steps with potential-difference
shaping, the same three-seed, 30-second evaluation produced:

| Policy | Mean food consumed | 95% margin |
|---|---:|---:|
| Random | 0.33 | 0.65 |
| Heuristic | 7.67 | 0.65 |
| Shaped PPO checkpoint | 6.33 | 1.73 |

The checkpoint's matched-seed improvement over random was **+6.0 ± 1.96 food**.
This satisfies the first curriculum gate: learned prey are substantially better
than random and approach the hand-coded heuristic baseline. It does not yet prove
energy management or predator avoidance.

Evidence is stored in
`reports/foraging-v1-shaped-40/experiments.{json,md}` and checkpoint
`checkpoints/foraging-v1-shaped/prey-update-000040.pt`.

## D016 — Potential-difference pursuit and evasion shaping

**Date:** 2026-07-16

**Decision:** In the predator–prey curriculum, reward predators for decreasing
distance to the nearest visible prey and reward prey for increasing distance or
breaking visibility from the nearest visible predator. Both use differences in
bounded sensor-derived potential, not absolute distance reward.

**Why:** Capture and death are even sparser than food contact. The foraging
experiment showed that outcome-only reward did not provide enough PPO signal in
roughly 41k environment steps. Dense progress gives pursuit/evasion gradients
while capture, survival, attack precision, and actual deaths remain the success
metrics.

**Guardrails:** Losing progress reverses earlier potential gains; stationary
agents cannot accumulate it indefinitely. A capture reward remains an order of
magnitude larger than pursuit shaping, and failed attacks remain penalized.

**Revisit if:** Predators learn to shadow without attacking, prey farm visibility
boundaries, or shaped reward rises without improvements in captures and survival.

## D017 — Predator pretraining with frozen prey and higher encounter density

**Date:** 2026-07-16

**Decision:** Add a curriculum phase that loads and freezes the validated foraging
prey policy, trains only predators, and temporarily reduces world size. After
predators demonstrate captures above random, return both policies to the default
100-unit ecosystem for joint fine-tuning.

**Why:** The first 40-update joint ecosystem run produced no captures over 40,960
environment steps. Predators made roughly 57–74 failed attacks per 1,024-step
rollout and twice drove the predator population to starvation. Simultaneous prey
adaptation and a large sparse arena made the first successful attack too rare.

**Tradeoff:** A smaller arena changes encounter density and may produce policies
that do not transfer. Egocentric observations contain local boundary distances and
no absolute coordinates, so transfer is plausible but must be measured in the
default arena.

**Implementation:** The trainer supports `--freeze-prey`, `--freeze-predators`,
and configurable `--world-size`. Frozen policies still act and are checkpointed,
but their optimizers do not update.

**Gate:** Predator pretraining is useful only if its checkpoint increases capture
rate or attack precision in the default 100-unit evaluation. Shaped pursuit reward
alone is insufficient.

### D017 follow-up — density and freezing were insufficient

The 40-update, 40,960-step predator-only run in a 50-unit arena produced **zero
captures**. It continued making roughly 57–80 failed attacks per rollout and drove
predators to starvation in multiple episodes. In contrast, the heuristic predator
captured prey within a 10-second smoke episode in the same arena.

This rules out broken attack mechanics and insufficient encounter density as the
primary blockers. The remaining acquisition problem is learning a coordinated
pursuit, alignment, and thresholded-attack sequence before sparse capture reward.
The next experiment will behavior-clone the heuristic predator into the shared
actor, then fine-tune with PPO. The clone must be evaluated independently; low
imitation loss alone is not evidence of capture behavior.

## D018 — Behavioral-cloning warm start for predator attacks

**Date:** 2026-07-16

**Decision:** Collect local-observation/action demonstrations from the heuristic
policy, behavior-clone only the shared actor, then initialize PPO from the cloned
checkpoint. Keep the critic randomly initialized and give PPO a fresh optimizer.

**Why:** D017 showed that PPO did not discover the coordinated pursuit, alignment,
and attack sequence even after encounter density was increased. The heuristic
already demonstrates that sequence, so imitation supplies an initialization
without giving the deployed actor privileged state.

**Sparse-action correction:** Only 10 of 3,072 predator demonstrations in the
deterministic focused dataset contained a positive attack action (0.326%). Plain
mean-squared error could minimize loss by predicting no attack. Predator cloning
therefore uses a configurable positive-attack weight and a stratified split that
keeps positive examples in both training and validation when possible.

**Focused evidence:** With two positive attacks held out, mean predicted attack
output on those examples rose from 0.00176 to 0.86949, recall at the 0.5 attack
threshold reached 1.0, and total validation MSE fell from 0.37841 to 0.02318.

**Guardrails:** The cloned critic remains untouched, behavioral-cloning Adam state
is not reused by PPO, and checkpoints load through the normal PPO path. These
metrics prove that the actor can imitate held-out attack decisions, not that it
can capture prey in closed-loop simulation.

**Next gate:** Measure capture rate and attack precision for the cloned policy in
both the small curriculum arena and the default 100-unit arena, then PPO fine-tune
against frozen prey only if it improves on random behavior.

## D019 — Rate-limited food saturation and energy-funded reproduction

**Date:** 2026-07-16

**Decision:** Add an opt-in ecology mode for continuous simulations. Food begins
at the configured initial count, consumed and expired items leave vacancies, and
a seeded fixed-rate source fills inactive slots toward `max_food`. Prey accumulate
meal reserves and predators accumulate capture reserves; eligible parents spend
both a configurable reserve threshold and energy cost to create an offspring in
an inactive stable slot.

**Why:** Immediate food replacement holds resource density artificially constant,
and permanent fish death makes every long viewer run converge toward an empty
tank. Rate-limited renewal introduces resource pressure, while reproduction makes
successful foraging and hunting affect future population size. Fixed capacity
retains predictable memory and rendering cost even if populations grow.

**Compatibility:** Ecology mode is disabled by default. Existing training retains
instant food replacement, no births, and its original episode semantics. Births
receive no direct reward, preventing agents from exploiting a newly added reward
instead of learning the existing energy and capture objectives.

**Determinism and identity guardrails:** Saturation discards unused spawn credit,
so a later vacancy cannot refill instantly. A capacity-blocked birth spends no
reserve or energy. Offspring use the lowest eligible inactive slot and initialize
all motion, action, reward, energy, cooldown, and reserve state. Slots killed in
the current transition cannot be reused until a later step; otherwise PPO would
lose the death mask and a GRU hidden state could cross agent identities.

**Original scope boundary (superseded in part by D020):** Reproduction propagates
the shared species policy rather than mutating neural weights. D020 later added
optional heritable physical traits while preserving that policy boundary, making
it possible to separate morphology selection from PPO parameter changes.

**Evidence:** Focused tests cover spawn timing and saturation, consumption and
expiry vacancies, both species' reproduction triggers, exact energy accounting,
capacity blocking, stable-slot terminal masks, seeded reset determinism, and the
disabled compatibility path.

**Revisit if:** Populations oscillate only because thresholds synchronize births,
food renewal cannot sustain the configured metabolism, or inherited morphology is
needed to answer a specific evolutionary research question.

## Evidence follow-ups — 2026-07-16

These entries extend the decisions above. They intentionally do not replace the
earlier failed runs or provisional conclusions.

### D002 follow-up — maximum-capacity batching remains faster than real time

The current observation batching path was measured at the configured fixed-array
maximum of 128 prey, 32 predators, and 120 food (280 active entities). The final
development-host run of 200 measured steps after 20 warmup steps produced
**157.82 steps/second**, **6.34 ms/step**, or **2.63× real time at 60 Hz**.
This supersedes the older throughput snapshots as the current implementation
measurement, but it is not a cross-hardware benchmark or a confidence interval.
The exact command and raw result are stored in
[`maximum-population-benchmark.json`](../reports/maximum-population-benchmark.json).

### D010 follow-up — recurrent support is implemented, not yet compared

Feed-forward and GRU actor-critic code paths, recurrent rollout sequences, hidden
state masking, checkpointing, and viewer inspection are covered by integration
tests. There is still no matched-seed, trained GRU-versus-feed-forward experiment.
Version one therefore cannot yet claim that memory improves foraging, evasion, or
predation, nor that its added rollout cost is justified.

The recurrent PPO updater now removes capacity columns that contain no valid
transition before permutation and minibatching. This is loss-equivalent to
explicitly compacting those sequences: a fixed-seed 24-active/128-capacity test
produces identical metrics and byte-identical parameter updates while retaining
the exact stored initial states, continuation masks, and death boundaries. At a
128-step horizon with 128-unit GRUs, the measured median update time fell from
1.3223 seconds to 0.2994 seconds (**4.42x faster**) on the development host. The
collector currently advances every recurrent slot during action inference. Ecology may create
a fish in a previously dead slot during the environment step, but the collector
now detects that `dead -> alive` transition and discards the empty slot's
pre-birth GRU output. Both actor and critic state are exactly zero at the
newborn's first observation, and the corresponding rollout continuation is
false. Capacity-wide inference remains a future optimization opportunity only if
active-slot gather/scatter preserves those lifecycle boundaries. Raw timing:
[`recurrent-sparse-update-benchmark.json`](../reports/recurrent-sparse-update-benchmark.json).

### D017 follow-up — a denser population curriculum acquires capture behavior

The next predator curriculum used a 40-unit world with 48 fixed heuristic prey,
8 predators, and 80 food. This increases target density while keeping prey policy
behavior constant. Evaluations used deterministic predator actions on matched
seeds 5101–5105, then repeated the same checkpoints in the default 100-unit,
24-prey, 4-predator world.

Predator-dense v1 acquired real closed-loop capture behavior. PPO update 30 had
the largest dense capture mean at 5.60 per 30-second episode, but update 10 was
retained as the balanced candidate: **5.40 captures**, **0.871 pooled attack
precision**, **0.8 failed attacks**, and full predator survival. The heuristic
still led with 11.20 captures. Default-world transfer remained weak: update 10
captured one prey in only one of five seeds (0.20 mean), so this does not satisfy
the transfer gate. Full raw episodes and protocol are in the
[`predator-dense-v1` report](../reports/predator-dense-v1/comparison.md).

Predator-dense v2 regressed in deterministic evaluation despite precise attacks
seen during stochastic training rollouts. Its best dense PPO result was update 10
with **1.60 captures**, **0.400 precision**, and **2.4 failed attacks**; no v2
checkpoint captured prey in the default arena. V2 is not promoted over v1. See
the matched [`predator-dense-v2` comparison](../reports/predator-dense-v2/comparison.md).

Predator-dense v3 used the calibrated v1 warm start. Update 20 was the best v3
PPO checkpoint: 1.40 dense captures with no failed attacks, plus two clean
default-world captures in two of five seeds (0.40 ± 0.48). This is the best
default-world count observed from the dense PPO series, but its interval includes
zero and the dense capture rate is well below v1 update 10. V3 update 20 advances
as a transfer candidate, not as proof of transfer. Raw evidence is in the
[`predator-dense-v3` report](../reports/predator-dense-v3/comparison.md).

### D018 follow-up — BC works locally; attack variance is calibrated separately

In the focused 12-unit arena, BC v1 averaged 6.375 captures with 0.850 pooled
precision over eight seeds, while BC v2 averaged 5.125 captures with 0.732
precision. In the denser 40-unit evaluation, BC v1 reached 4.40 captures and
0.880 precision, versus BC v2 at 1.40 and 0.259. Neither BC checkpoint established
default-world transfer. These outcomes show that held-out imitation recall can
become local closed-loop capture behavior, but not that the clone generalizes.

The PPO warm start now treats attack exploration variance separately from smooth
movement exploration. The calibrated v1 artifact preserves the cloned actor and
movement log standard deviations at -0.5 while setting only attack log standard
deviation to **-2.0**. On the same eight focused seeds it produced 6.50 captures
and 0.839 pooled precision, close to uncalibrated v1 rather than a material
closed-loop regression. This is a calibration decision, not evidence of improved
transfer. Artifacts: [calibrated checkpoint](../checkpoints/predator-bc-v1-calibrated/predator.pt)
and [focused evaluation](../checkpoints/predator-bc-v1-calibrated/eval-small.json).

### D019 follow-up — ecology is available to headless training

The optional ecology configuration is now exposed by the headless trainer with
flags for food spawn rate and prey/predator reproduction thresholds. Rollout and
update metrics report both species' births plus mean and final alive populations.
The default remains disabled, preserving instant food replacement and no-birth
episodic training. This completes integration and observability, but no long-run
multi-seed ecology experiment yet establishes population stability, sustainable
energy parameters, or emergent population cycles.

## D020 — Morphology may mutate; shared policy weights do not

**Decision:** Continuous ecology can optionally mutate three heritable physical
traits at reproduction: maximum-speed, body-radius, and vision-range multipliers.
Every founder starts at `1.0`. Each offspring inherits its parent's three values,
then receives independent Gaussian perturbations from the environment's seeded
random stream, clipped to configurable lower and upper bounds. Mutation is off by
default; when off, inheritance is exact.

**Why:** Larger populations only create meaningful evolutionary variation when
individual differences can be inherited and selected. Physical multipliers offer
a small, interpretable genotype while preserving fixed-capacity vectorized arrays.
They affect acceleration/speed caps, wall and food contact radius, predator capture
reach, sensing distance, self maximum-speed observations, and perceived relative
size. Replays and the viewer expose the values. Policy parameters remain shared by
species so a morphology experiment cannot silently turn into neuroevolution.

**Guardrails:** Empty slots are neutral (`1.0`), newborn mutation is deterministic
for a seed, bounds must be positive and include `1.0`, and mutation does not run
unless ecological reproduction is active. Population capacity remains unchanged.

## Evidence follow-ups — local teachers, default predation, and ecology

### D018 follow-up — imitation teachers must obey decentralized execution

The earlier heuristic teacher selected targets from authoritative global arrays,
although the cloned actor receives only local cone/proximity observations. This
made sparse-arena demonstrations internally inconsistent: identical actor-visible
states could receive actions aimed at different invisible targets. New
`LocalHeuristicPreyPolicy` and `LocalHeuristicPredatorPolicy` controllers are
strict functions of the encoded observation and alive mask, and actively scan
when no target is visible. The older behavior is retained under explicit
`PrivilegedHeuristic*` names for historical comparison only.

In the default 100-unit tank, the local teacher averaged 5.25 captures at 0.982
attack precision over 20 matched 60-second seeds. A 65,536-sample predator clone
reached held-out MSE 0.0091 and 100% recall on the six held-out positive attack
states. Closed-loop evaluation then averaged **2.35 captures**, succeeded in
18/20 episodes, kept every predator alive, and used 0.625 eligible attacks per
predator-minute. Random predators captured nothing and all starved. The clone's
approximate t-based 95% capture interval was 1.80 to 2.90.

A short PPO continuation preserved rather than clearly improved that result.
Update 5 averaged 2.45 captures on the same 20 seeds; its paired difference from
the clone was 0.10 with a 95% interval from -0.92 to 1.12. Later updates reduced
attack frequency and captures despite improving measured closing progress, so
update 5 is retained and no PPO-improvement claim is made. Evidence:
[`predator-local-bc-v1`](../reports/predator-local-bc-v1/) and
[`predator-local-ppo-v1`](../reports/predator-local-ppo-v1/).

### D010 follow-up — the first trained GRU does not beat feed-forward PPO

The first recurrent prey run used the same 40,960 environment-step budget as the
selected feed-forward prey. Across five 30-second evaluation seeds, random ate
0 food, the feed-forward policy averaged 7.0, and the GRU averaged 2.4. The GRU
therefore demonstrates that the recurrent training/checkpoint/viewer path works
and learns above random, but not that memory is beneficial at this budget. It is
an explicit negative result, not a reason to select the recurrent policy. See
[`foraging-ff-vs-gru-v1`](../reports/foraging-ff-vs-gru-v1/experiments.md).

### D015 follow-up — all requested evaluation shifts have been exercised

The selected feed-forward pair was evaluated with random and actor-visible
heuristic controls over both curriculum stages, five matched seeds, and all
eight scenarios: default, sparse and dense resources, clustered and depth-biased
food, low and high population, and observation noise. The learned predator
captured prey in every ecosystem scenario. Paired capture improvement over
random had a positive 95% interval in seven of eight 30-second cells; the short
default cell's interval crossed zero, so the separate 20-seed default study is
the authoritative default-transfer evidence. See the
[`version-one generalization matrix`](../reports/version-one-generalization/README.md).

### D019/D020 follow-up — ecology is sensitive, not yet at equilibrium

Three mutation-enabled ecology regimes were evaluated for 180 simulated seconds
over five seeds each. With learned policies, resource-limited renewal and slower
reproduction avoided total prey or predator collapse in all five seeds. The
default regime lost all predators in two seeds. This validates continuous food
renewal, funded reproduction, mutation, and diagnostics under non-smoke settings,
but does not establish a stable ecological equilibrium. The current lesson is to
treat food renewal and reproduction thresholds as experimental factors rather
than cosmetic viewer settings. Raw population curves and the summary are in the
[`ecology stability study`](../reports/ecology-stability/README.md).

### D013 follow-up — selected learned behavior has an exact replay artifact

`replays/selected-v1-seed14001.npz` records the selected learned pair for 3,600
steps in the default ecosystem. Exact action replay reproduces every reward,
death/alive mask, viewer frame, and terminal flag. The episode contains 11 food
consumptions, 3 captures, one failed attack, and all four predators alive at 60
seconds.

### D015 follow-up — noise training and predator exposure are negative/mixed

A feed-forward prey trained from scratch with observation noise standard
deviation 0.03 used the same 40,960-step budget as the clean reference. On five
noisy evaluation seeds it averaged 4.2 food and spent 2.13 energy units per food;
the clean-trained policy averaged 6.0 food and 0.56 energy per food. Noise is now
supported end to end, but this schedule did not regularize the policy and is not
selected. Evidence: [`foraging-noise-v1`](../reports/foraging-noise-v1/experiments.md).

Prey trained in the predator curriculum was then compared with prey trained only
for foraging against the same selected predator. Predator-exposed prey ate more
food in default, low-population, high-population, and noisy scenarios, with
paired food intervals excluding zero. Survival differences were unresolved, and
detection-conditioned evasion progress did not improve. The result supports
better ecosystem foraging, not a claim of learned fleeing. Evidence:
[`prey-predator-ablation-v1`](../reports/prey-predator-ablation-v1/experiments.md).

An observation-respecting prey clone was subsequently trained on 356,270 local
teacher samples. Against the same selected predator, it reduced the fraction of
living-prey transitions with a visible predator from 0.208 (foraging PPO) and
0.173 (ecosystem PPO) to **0.057**. Its escape alignment was -0.135 versus -0.345
for foraging PPO; the paired improvement was +0.210 with a 95% interval
[0.155, 0.264]. The negative absolute alignment reflects inertia during the
remaining visible transitions, while the much lower exposure shows that the
clone turns to break the cone. Mean survival rose to 56.12 seconds, but survival
fraction was not clearly above ecosystem PPO. Evidence:
[`prey-evasion-v1`](../reports/prey-evasion-v1/experiments.md).

A five-update PPO continuation regressed the cloned behavior: food consumption
fell from 17.0 to 9.6, visible exposure rose from 0.057 to 0.082, and alignment
worsened from -0.135 to -0.195. The clone remains the evasion candidate and the
PPO continuation is retained as a negative result. Evidence:
[`prey-evasion-ppo-v1`](../reports/prey-evasion-ppo-v1/experiments.md).

## Current open questions

1. How many foraging environment steps are needed before predator introduction?
2. How much independent-training-seed variance does the local behavior clone have?
3. Does the centralized aggregate critic outperform a local critic?
4. Does GRU memory improve behavior enough to justify recurrent rollout cost?
5. Which observation-noise level improves transfer without slowing learning?
6. Do default predator/prey energy parameters avoid collapse after both policies learn?
7. Is spatial indexing needed beyond roughly 250 entities, or is current vectorization sufficient?

The maximum-capacity result weakens the immediate case for spatial indexing,
though profiling on target training hardware is still required. Default-world
predator transfer and the first generalization matrix are now demonstrated for
one training run. The main new follow-ups are:

8. Does the local-observation BC plus PPO curriculum reproduce across independent training seeds?
9. Can recurrent PPO outperform feed-forward PPO with longer budgets or tasks that require memory?
10. Which ecology parameters avoid collapse over substantially longer runs?
11. Do inherited morphology distributions shift through selection when tracked by lineage?

## Evidence locations

- Authoritative specification: [`design.md`](design.md)
- Experiment procedure: [`experiments.md`](experiments.md)
- Research report template: [`research-report-template.md`](research-report-template.md)
- First sparse-reward report: `../reports/foraging-v1-40/experiments.md`
- Current version-one status: `../reports/version-one-status.md`
- Predator dense v1: `../reports/predator-dense-v1/comparison.md`
- Predator dense v2: `../reports/predator-dense-v2/comparison.md`
- Predator dense v3: `../reports/predator-dense-v3/comparison.md`
- Local-teacher predator selection: `../reports/predator-local-bc-v1/`
- Local-teacher PPO continuation: `../reports/predator-local-ppo-v1/`
- FF versus GRU: `../reports/foraging-ff-vs-gru-v1/experiments.md`
- Generalization matrix: `../reports/version-one-generalization/README.md`
- Ecology stability study: `../reports/ecology-stability/README.md`
- Selected replay: `../replays/selected-v1-seed14001.npz`
- Maximum-population benchmark: `../reports/maximum-population-benchmark.json`
- Sparse recurrent PPO benchmark: `../reports/recurrent-sparse-update-benchmark.json`
- Simulation and RL tests: `../tests/`
- Performance entry point: `python -m fish_tank.benchmark`
- Training entry point: `python -m fish_tank.train`
- Experiment entry point: `python -m fish_tank.experiments`
