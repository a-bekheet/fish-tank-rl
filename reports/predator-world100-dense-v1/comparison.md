# Predator world100-dense-v1 comparison

This phase tests whether beginning directly in a 100-unit arena with more prey
and predators improves transfer beyond the earlier 40-unit dense curriculum.
The shaped prey policy was frozen during PPO training. Evaluation instead fixes
the stronger heuristic prey controller for every policy so predator comparisons
use identical opponents and matched seeds 7201–7205.

## Training protocol

The predator resumed from dense-v1 update 10 because it had the strongest prior
balance of dense captures and attack precision, and unlike the behavioral-cloning
checkpoint it carried PPO optimizer moments. Its actor and critic use two 256-unit
hidden layers; the frozen prey uses two 128-unit layers. The resumed optimizer
kept its moments but used the current run's conservative `3e-5` learning rate.

```bash
python -m fish_tank.train --stage ecosystem --freeze-prey \
  --world-size 100 --prey 64 --predators 12 --food 120 \
  --updates 40 --environments 8 --horizon 128 --backend process --seed 7101 \
  --prey-hidden-sizes 128,128 --predator-hidden-sizes 256,256 \
  --learning-rate 3e-5 --epochs 2 --minibatch-size 1024 \
  --episode-seconds 180 \
  --prey-checkpoint checkpoints/foraging-v1-shaped/prey-update-000040.pt \
  --predator-checkpoint checkpoints/predator-dense-v1/predator-update-000010.pt \
  --checkpoint-directory checkpoints/predator-world100-dense-v1 \
  --checkpoint-interval 10
```

The 40,960-step run produced 5 stochastic training captures and 6,991 failed
attacks. Checkpoint filenames count updates in this phase; their internal PPO
update counts are 20, 30, 40, and 50 because the source already contained ten
updates.

## Evaluation protocol

Each value below is a five-seed capture mean ± normal 95% confidence margin.
Precision pools captures and failed attacks over all five episodes. Every raw
episode, full environment configuration, energy statistic, terminal reason, and
population statistic is retained in the adjacent JSON file.

```bash
python -m fish_tank.evaluation \
  --policy POLICY [--predator-checkpoint CHECKPOINT] \
  --stage ecosystem --episodes 5 --seed-start 7201 --episode-seconds 60 \
  --world-size 100 --prey PREY --predators PREDATORS --food FOOD \
  --output reports/predator-world100-dense-v1/SCENARIO-POLICY.json
```

### Training density: world 100, 64 prey, 12 predators, 120 food

| Predator | Captures | Per-seed captures | Failed attacks | Precision | Survival |
|---|---:|---|---:|---:|---:|
| Random | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 397.0 | 0.000 | 0.00 |
| Heuristic | 3.20 ± 1.44 | 2, 4, 5, 1, 4 | 0.6 | 0.842 | 1.00 |
| Calibrated BC | 0.40 ± 0.48 | 0, 0, 1, 1, 0 | 0.2 | 0.667 | 1.00 |
| Prior dense-v1 update 10 | 1.00 ± 0.00 | 1, 1, 1, 1, 1 | 1.8 | 0.357 | 1.00 |
| Prior dense-v3 update 20 | 0.20 ± 0.39 | 0, 0, 0, 0, 1 | 3.2 | 0.059 | 1.00 |
| World100 update 10 | **1.40 ± 0.48** | 1, 1, 1, 2, 2 | 4.2 | 0.250 | 1.00 |
| World100 update 20 | 1.00 ± 0.62 | 2, 1, 1, 1, 0 | 23.0 | 0.042 | 1.00 |
| World100 update 30 | 0.60 ± 0.78 | 0, 2, 0, 0, 1 | 6.6 | 0.083 | 1.00 |
| World100 update 40 | 0.20 ± 0.39 | 0, 0, 0, 0, 1 | 14.8 | 0.013 | 1.00 |

Update 10 is the best new checkpoint at training density and captures in every
seed. It improves the prior checkpoint's count from 1.0 to 1.4, but its precision
falls from 0.357 to 0.250. More PPO updates do not improve acquisition and markedly
increase false attacks. The heuristic remains more than twice as productive.

### Sparse default: world 100, 24 prey, 4 predators, 80 food

| Predator | Captures | Per-seed captures | Failed attacks | Precision | Survival |
|---|---:|---|---:|---:|---:|
| Random | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 132.0 | 0.000 | 0.00 |
| Heuristic | 1.20 ± 0.73 | 0, 1, 2, 2, 1 | 0.4 | 0.750 | 1.00 |
| Calibrated BC | 0.20 ± 0.39 | 0, 0, 1, 0, 0 | 0.0 | 1.000 | 1.00 |
| Prior dense-v1 update 10 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.2 | 0.000 | 1.00 |
| Prior dense-v3 update 20 | 0.20 ± 0.39 | 0, 1, 0, 0, 0 | 0.0 | 1.000 | 1.00 |
| World100 update 10 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.6 | 0.000 | 1.00 |
| World100 update 20 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.6 | 0.000 | 1.00 |
| World100 update 30 | 0.20 ± 0.39 | 1, 0, 0, 0, 0 | 0.0 | 1.000 | 1.00 |
| World100 update 40 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.6 | 0.000 | 1.00 |

High population improves acquisition at the density used for training, but it
does **not** establish reliable sparse transfer. Only update 30 captures in the
default scenario, once in one seed; its interval includes zero and merely ties
the calibrated BC and prior v3 transfer checkpoint. Update 10 should remain the
dense demonstrator, while no world100-dense checkpoint should replace the prior
transfer candidate based on these data.

## Decision

Increasing population is useful as an acquisition curriculum, not as a complete
solution to sparse-world generalization. The non-monotonic checkpoint results and
attack-precision collapse argue for checkpoint selection on held-out density
mixtures and for explicitly training across densities rather than spending more
updates in one high-density distribution.
