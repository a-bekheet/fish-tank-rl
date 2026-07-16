# Version-one research status

**Evidence snapshot:** 2026-07-16

The complete simulation, viewer, training, replay, continuous ecology, and
heritable-morphology pipeline is implemented. Learned prey forage above random,
and a predator trained from actor-visible demonstrations followed by PPO now
captures prey reliably in the default 100-unit tank. The full requested
evaluation-shift matrix and a preliminary ecology stability study are complete.

Version one is usable, but the first research report is still preliminary:
several model comparisons have only one training seed, the trained GRU is weaker
than the feed-forward prey at the tested budget, and default ecology is not yet a
stable equilibrium in every seed.

## Requirement and evidence matrix

| Requirement | Status | Evidence | Remaining research gate |
|---|---|---|---|
| Authoritative headless 3D environment and separate browser viewer | Implemented | 117 Python tests; live/replay viewer exposes observations, actions, rewards, energy, cooldown, GRU state, populations, and traits | Capture a browser screenshot only if a static publication artifact is needed |
| Fixed-capacity state supports hundreds of entities | Demonstrated on development host | [Final 280-entity benchmark](maximum-population-benchmark.json): 157.82 steps/s, 6.34 ms/step, 2.63× real time | Cross-hardware variance |
| Continuous inertial controls and explicit timed predator attack | Implemented and learned | Environment tests plus default-world learned-predator report | None for implementation |
| Egocentric cone/proximity observations with fixed masked slots | Implemented and tested | Exact batching parity, local-basis, masking, noise, and hidden-state-invariance tests | None for implementation |
| Shared PPO, centralized critic, vector collection, checkpoint resume | Implemented | Feed-forward and GRU training/checkpoint integration tests; full training metadata on new checkpoints | Centralized-versus-local critic ablation |
| Prey learns foraging above random | Demonstrated | [Foraging report](foraging-v1-shaped-40/experiments.md): 6.33 food versus random 0.33 over three seeds | Independent training seeds |
| Predator captures and times attacks above random in the default tank | **Demonstrated** | [Local BC selection data](predator-local-bc-v1/default100-checkpoint.json): 2.35 captures over 20 unseen 60-second seeds, captures in 18/20, approximate 95% CI 1.80–2.90; matched random is 0/20 | Independent training seeds |
| PPO predator refinement | Demonstrated, no proven improvement over BC | [Five-update PPO selection](predator-local-ppo-v1/default100-update5-selection.json): 2.45 captures; paired PPO-minus-BC mean 0.10, CI -0.92–1.12 | Longer multi-seed tuning without suppressing attack frequency |
| Actor-visible reference policies | Implemented | `LocalHeuristic*` policies use only the encoded observation; tests prove invariance to hidden global state and active targetless search | Privileged aliases remain only for historical comparisons |
| Recurrent PPO and lifecycle-safe GRU state | Implemented and trained | [FF-versus-GRU report](foraging-ff-vs-gru-v1/experiments.md); [sparse updater benchmark](recurrent-sparse-update-benchmark.json) | GRU scored below FF at this budget; repeat across training seeds/budgets |
| Training with and without observation noise | Implemented and compared | [Noise ablation](foraging-noise-v1/experiments.md): noise training scored 4.2 food under noisy evaluation versus 6.0 for clean training | Try schedules/levels and independent training seeds; current result is negative |
| Prey training with and without predators | Compared | [Predator-exposure ablation](prey-predator-ablation-v1/experiments.md): exposure improved food intake across four scenarios but not resolved survival/evasion | Independent training seeds and better evasion curriculum |
| Prey responds to predators and breaks visibility | Demonstrated for local clone | [Prey-evasion report](prey-evasion-v1/experiments.md): visible fraction 0.057 versus 0.208 for foraging PPO; escape-alignment improvement +0.210, CI 0.155–0.264 | Survival-fraction improvement remains unresolved; add PPO continuation |
| Behavior and ecology diagnostics | Implemented | Energy/event efficiency, evasion and closing progress, attack rate, collapse time, and one-second population curves in evaluation JSON | Robust interception/blind-spot metrics remain intentionally unclaimed |
| Generalization across populations, food layouts, and noise | **Demonstrated for one selected checkpoint** | [Eight-scenario matrix](version-one-generalization/README.md), 240 episodes across both stages | Independent training seeds and longer episodes |
| Continuous food spawning and nutrition-funded reproduction | Implemented and evaluated | [Ecology study](ecology-stability/README.md), three regimes × three policies × five seeds | Tune default regime; default learned predators collapse in 2/5 seeds |
| Heritable mutation | Implemented | D020 in the [decision notebook](../docs/decision-notebook.md); seeded bounded speed/radius/vision inheritance, replay, rendering, and trait tests | Lineage/selection analysis; neural weights deliberately remain shared |
| Deterministic checkpoint replay | Demonstrated | `replays/selected-v1-seed14001.npz` exactly replays 3 captures and 11 food consumptions over 3,600 steps | None |

## Current model selection

- **Prey:** `checkpoints/foraging-v1-shaped/prey-update-000040.pt`.
- **Predator teacher:** observation-respecting `LocalHeuristicPredatorPolicy`;
  privileged global-state teachers are no longer used for new imitation runs.
- **Predator clone:** `checkpoints/predator-local-bc-v1/predator.pt` is the
  strongest statistically evaluated default-world clone.
- **Selected PPO curriculum pair:** prey above plus
  `checkpoints/predator-local-ppo-v1/predator-update-000005.pt`. Later PPO
  updates reduced attack frequency and capture count, so update 5 is retained.
- **GRU prey comparison:** `checkpoints/foraging-gru-v1/prey-update-000040.pt`;
  it beats random but trails the feed-forward prey at the matched environment-step
  budget.

## Validation completed in this snapshot

- Ruff: clean.
- Python: 117 tests passed.
- Browser: 4/4 tests passed.
- Production viewer: Vite build passed; the single 508 kB bundle triggers the
  existing advisory size warning.
- Learned replay: exact deterministic reproduction passed for all 3,600 steps.

## Remaining evidence before a strong research claim

1. Repeat feed-forward, GRU, clean, noisy, predator-free, and predator-present
   training across at least three independent training seeds. Evaluation seeds
   alone do not measure optimizer/run variance.
2. Tune the continuous default ecology until both populations avoid collapse
   across longer runs, then quantify heritable-trait selection by lineage rather
   than merely demonstrating mutation mechanics.
3. Compare the centralized critic with an otherwise matched local critic.
4. Profile and code-split the viewer bundle if initial page-load size matters;
   rendering/training throughput is already decoupled.

Detailed chronology and rationale remain in the
[living decision notebook](../docs/decision-notebook.md). The integrated narrative
is the [first research report](first-research-report.md).
