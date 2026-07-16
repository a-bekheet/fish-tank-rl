# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| foraging-ppo | ecosystem | default | uniform | 0.000 | 11.800 ± 2.183 | 4.200 ± 2.269 | 0.825 ± 0.095 | 1.000 ± 0.000 | 0.812 ± 0.256 |
| ecosystem-ppo | ecosystem | default | uniform | 0.000 | 20.400 ± 3.900 | 3.000 ± 1.240 | 0.875 ± 0.052 | 1.000 ± 0.000 | 0.820 ± 0.180 |
| local-clone | ecosystem | default | uniform | 0.000 | 17.000 ± 5.073 | 3.200 ± 2.432 | 0.867 ± 0.101 | 1.000 ± 0.000 | 0.883 ± 0.142 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Escape alignment | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| foraging-ppo | ecosystem | default | 0.479 ± 0.070 | 0.920 ± 0.735 | -0.033 ± 0.007 | -0.345 ± 0.032 | 0.088 ± 0.004 | 0.000 ± 0.000 | 1.300 ± 0.733 | n/a | n/a |
| ecosystem-ppo | ecosystem | default | 0.353 ± 0.069 | 1.092 ± 0.679 | -0.046 ± 0.011 | -0.353 ± 0.020 | 0.069 ± 0.005 | 0.000 ± 0.000 | 0.950 ± 0.360 | n/a | n/a |
| local-clone | ecosystem | default | 0.723 ± 0.216 | 1.269 ± 0.712 | -0.081 ± 0.018 | -0.135 ± 0.054 | 0.020 ± 0.004 | 0.000 ± 0.000 | 0.900 ± 0.592 | n/a | n/a |
