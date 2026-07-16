# Predator dense-v2 checkpoint comparison

Predators were evaluated deterministically against the same fixed heuristic prey
controller used for v1. Every policy uses matched seeds 5101–5105. Capture rate is
mean captures per episode ± the normal 95% confidence margin; failed attacks are
the per-episode mean; precision pools all five seeds. Raw episode data and exact
checkpoint paths are in the adjacent JSON files and `manifest.json`.

## Protocol

```bash
python -m fish_tank.evaluation \
  --policy POLICY [--predator-checkpoint CHECKPOINT] \
  --stage ecosystem --episodes 5 --seed-start 5101 \
  --episode-seconds 30 --world-size 40 \
  --prey 48 --predators 8 --food 80 --output DENSE_JSON

python -m fish_tank.evaluation \
  --policy POLICY [--predator-checkpoint CHECKPOINT] \
  --stage ecosystem --episodes 5 --seed-start 5101 \
  --episode-seconds 60 --world-size 100 \
  --prey 24 --predators 4 --food 80 --output DEFAULT_JSON
```

## Dense curriculum: world 40, 48 prey, 8 predators, 80 food, 30 seconds

| Predator | Capture rate | Per-seed captures | Failed attacks | Precision | Survival |
|---|---:|---|---:|---:|---:|
| Random | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 227.6 | 0.000 | 1.00 |
| Heuristic | 11.20 ± 2.93 | 17, 11, 9, 9, 10 | 1.0 | 0.918 | 1.00 |
| BC v2 | 1.40 ± 1.00 | 1, 0, 2, 3, 1 | 4.0 | 0.259 | 1.00 |
| Dense PPO update 10 | 1.60 ± 1.59 | 4, 1, 0, 3, 0 | 2.4 | 0.400 | 1.00 |
| Dense PPO update 20 | 0.60 ± 0.78 | 0, 0, 2, 1, 0 | 1.0 | 0.375 | 1.00 |
| Dense PPO update 30 | 0.20 ± 0.39 | 0, 0, 0, 0, 1 | 1.2 | 0.143 | 1.00 |
| Dense PPO update 40 | 1.40 ± 0.78 | 1, 2, 0, 2, 2 | 5.8 | 0.194 | 1.00 |

Update 10 is the best v2 PPO checkpoint by both capture rate and precision, but
its confidence interval includes zero and it captures in only three of five
seeds. Update 40 is more seed-consistent but pays for the same mean as BC v2 with
the most failed attacks. All v2 policies survive, so survival does not distinguish
useful predation from passive energy-conserving behavior. The heuristic remains
far ahead.

## Default transfer: world 100, 24 prey, 4 predators, 80 food, 60 seconds

| Predator | Capture rate | Per-seed captures | Failed attacks | Precision | Survival |
|---|---:|---|---:|---:|---:|
| Random | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 132.0 | 0.000 | 0.00 |
| Heuristic | 1.40 ± 1.33 | 1, 1, 0, 1, 4 | 0.0 | 1.000 | 1.00 |
| BC v2 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.8 | 0.000 | 1.00 |
| Dense PPO update 10 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.0 | 0.000 | 1.00 |
| Dense PPO update 20 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.0 | 0.000 | 1.00 |
| Dense PPO update 30 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.4 | 0.000 | 1.00 |
| Dense PPO update 40 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.2 | 0.000 | 1.00 |

No v2 learned policy captures prey in the default arena. Their full survival and
near-absence of attacks indicate conservative behavior, not successful transfer.

## v1 versus v2

| Checkpoint | Dense captures v1 → v2 | Dense precision v1 → v2 | Dense failed attacks v1 → v2 | Default captures v1 → v2 |
|---|---:|---:|---:|---:|
| BC | 4.40 → 1.40 | 0.880 → 0.259 | 0.6 → 4.0 | 0.00 → 0.00 |
| Update 10 | 5.40 → 1.60 | 0.871 → 0.400 | 0.8 → 2.4 | 0.20 → 0.00 |
| Update 20 | 3.80 → 0.60 | 0.388 → 0.375 | 6.0 → 1.0 | 0.00 → 0.00 |
| Update 30 | 5.60 → 0.20 | 0.459 → 0.143 | 6.6 → 1.2 | 0.00 → 0.00 |
| Update 40 | 5.00 → 1.40 | 0.397 → 0.194 | 7.6 → 5.8 | 0.20 → 0.00 |

V2 is a clear regression in capture rate at every matched dense checkpoint. Some
later v2 checkpoints fail less often than v1, but they also attack and capture far
less, so this is not an efficiency improvement. In particular, the precise attacks
seen in v2's stochastic training rollouts did not carry into deterministic
world-40 evaluation or default-world transfer. V1 update 10 remains the strongest
balanced learned predator: 5.40 dense captures at 0.871 precision and the only
clean successful attack observed in default-world transfer. V2 should not replace
v1 for evaluation or viewer defaults without further training changes.
