# Predator dense-v3 checkpoint comparison

Predators act deterministically against fixed heuristic prey on matched seeds
5101–5105. Capture rate is mean captures per episode ± the normal 95% confidence
margin. Precision pools captures and failed attacks across all five seeds. The
random and heuristic baselines were rerun because older serialized configurations
predated the disabled-by-default ecology field.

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
| Calibrated BC v1 | 4.20 ± 2.00 | 4, 2, 8, 4, 3 | 1.0 | 0.808 | 1.00 |
| Dense PPO update 10 | 0.60 ± 0.48 | 1, 1, 0, 1, 0 | 0.2 | 0.750 | 1.00 |
| Dense PPO update 20 | 1.40 ± 1.00 | 3, 1, 0, 2, 1 | 0.0 | 1.000 | 1.00 |
| Dense PPO update 30 | 1.00 ± 1.07 | 3, 0, 1, 0, 1 | 0.0 | 1.000 | 1.00 |
| Dense PPO update 40 | 1.00 ± 0.62 | 1, 0, 1, 2, 1 | 0.4 | 0.714 | 1.00 |

The calibrated BC remains the strongest dense v3-suite checkpoint by capture
count. PPO sharply reduces capture frequency from that initialization. Update 20
is the best PPO checkpoint: it captures in four of five dense seeds without a
failed attack, while later training does not improve capture rate.

## Default transfer: world 100, 24 prey, 4 predators, 80 food, 60 seconds

| Predator | Capture rate | Per-seed captures | Failed attacks | Precision | Survival |
|---|---:|---|---:|---:|---:|
| Random | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 132.0 | 0.000 | 0.00 |
| Heuristic | 1.40 ± 1.33 | 1, 1, 0, 1, 4 | 0.0 | 1.000 | 1.00 |
| Calibrated BC v1 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.0 | 0.000 | 1.00 |
| Dense PPO update 10 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.0 | 0.000 | 1.00 |
| Dense PPO update 20 | 0.40 ± 0.48 | 0, 1, 0, 0, 1 | 0.0 | 1.000 | 1.00 |
| Dense PPO update 30 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.0 | 0.000 | 1.00 |
| Dense PPO update 40 | 0.00 ± 0.00 | 0, 0, 0, 0, 0 | 0.0 | 0.000 | 1.00 |

Update 20 is the only v3 PPO checkpoint to transfer any captures: two clean
captures in two different seeds. Its 0.40 ± 0.48 interval still includes zero,
so transfer is promising but not reliable.

## Cross-version conclusion

V1 update 10 remains the strongest dense PPO result (5.40 captures at 0.871
precision), while v3 update 20 is the strongest deterministic **transfer
candidate** (0.40 default-world captures, two of five seeds, no failures). V3
therefore improves the best observed default-world count over v1's 0.20 and v2's
zero, but gives up substantial dense capture ability. The selected v3 checkpoint
is `checkpoints/predator-dense-v3/predator-update-000020.pt`; it should advance to
expanded-seed transfer evaluation, not be treated as a completed transfer result.
