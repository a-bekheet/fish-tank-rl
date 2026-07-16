# Predator dense-v1 checkpoint comparison

Prey use the same fixed heuristic controller in every cell. Predator policies are
evaluated deterministically on matched seeds 5101–5105. Capture values are the
five-seed mean ± normal 95% confidence margin. Precision is pooled successful
captures divided by all successful and failed attacks. Raw per-episode metrics and
complete environment configuration are in the adjacent JSON files.

## Protocol and commands

Evaluator protocol 1 was used with deterministic predator actions and a fixed
`HeuristicPreyPolicy`. Baselines substitute `predator-random` or
`predator-heuristic` for `POLICY`; checkpoints use `predator-checkpoint` plus the
corresponding path recorded in `manifest.json`.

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

| Predator | Captures | Per-seed captures | Failed attacks | Precision | Predator survival |
|---|---:|---|---:|---:|---:|
| Random | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 227.6 | 0.000 | 1.00 |
| Heuristic | 11.20 ± 2.93 | 17, 11, 9, 9, 10 | 1.0 | 0.918 | 1.00 |
| BC v1 | 4.40 ± 1.47 | 4, 2, 6, 6, 4 | 0.6 | 0.880 | 1.00 |
| Dense PPO update 10 | 5.40 ± 2.02 | 7, 2, 7, 7, 4 | 0.8 | 0.871 | 1.00 |
| Dense PPO update 20 | 3.80 ± 2.27 | 7, 3, 6, 2, 1 | 6.0 | 0.388 | 1.00 |
| Dense PPO update 30 | 5.60 ± 2.02 | 8, 7, 6, 5, 2 | 6.6 | 0.459 | 1.00 |
| Dense PPO update 40 | 5.00 ± 1.96 | 6, 8, 4, 5, 2 | 7.6 | 0.397 | 1.00 |

All learned checkpoints capture prey in every dense seed and decisively outperform
random. Update 30 has the highest PPO capture mean, but update 10 retains much
better attack precision and is the strongest balanced PPO checkpoint. Later PPO
updates increase failed attacks and do not show monotonic improvement. The
heuristic remains substantially ahead in capture count.

## Default transfer: world 100, 24 prey, 4 predators, 80 food, 60 seconds

| Predator | Captures | Per-seed captures | Failed attacks | Precision | Predator survival |
|---|---:|---|---:|---:|---:|
| Random | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 132.0 | 0.000 | 0.00 |
| Heuristic | 1.40 ± 1.33 | 1, 1, 0, 1, 4 | 0.0 | 1.000 | 1.00 |
| BC v1 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.0 | 0.000 | 1.00 |
| Dense PPO update 10 | 0.20 ± 0.39 | 1, 0, 0, 0, 0 | 0.0 | 1.000 | 1.00 |
| Dense PPO update 20 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 8.4 | 0.000 | 1.00 |
| Dense PPO update 30 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 27.2 | 0.000 | 1.00 |
| Dense PPO update 40 | 0.20 ± 0.39 | 1, 0, 0, 0, 0 | 26.0 | 0.008 | 1.00 |

Dense-world acquisition does not yet transfer reliably to the default arena.
Updates 10 and 40 each capture one prey in one of five seeds, and their confidence
intervals include zero. BC v1 never attacks in this scenario. Random predators
starve in every seed after roughly 35 seconds; learned policies survive, but
survival without reliable captures is not sufficient evidence of successful
predation. Update 10 is the best candidate for the next transfer-focused phase.
