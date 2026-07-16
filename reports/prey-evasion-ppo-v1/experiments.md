# Fish Tank RL experiment report

Values are multi-seed means with 95% confidence intervals.

| Policy | Stage | Scenario | Food distribution | Noise | Food consumed | Captures | Prey survival | Predator survival | Attack precision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| local-clone | ecosystem | default | uniform | 0.000 | 17.000 ± 5.073 | 3.200 ± 2.432 | 0.867 ± 0.101 | 1.000 ± 0.000 | 0.883 ± 0.142 |
| clone-ppo5 | ecosystem | default | uniform | 0.000 | 9.600 ± 3.197 | 3.400 ± 2.525 | 0.858 ± 0.105 | 1.000 ± 0.000 | 0.978 ± 0.044 |

## Behavior diagnostics

Progress is signed metres per valid same-target transition: positive prey evasion increases separation and positive predator closing reduces it. Energy ratios are omitted when no food/capture occurred. Attack commands include outputs during cooldown; attempts count only cooldown-eligible attacks.

| Policy | Stage | Scenario | Prey energy / food | Predator energy / capture | Evasion progress | Escape alignment | Closing progress | Attack command fraction | Attempts / predator-minute | Prey collapse (s) | Predator collapse (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| local-clone | ecosystem | default | 0.723 ± 0.216 | 1.269 ± 0.712 | -0.081 ± 0.018 | -0.135 ± 0.054 | 0.020 ± 0.004 | 0.000 ± 0.000 | 0.900 ± 0.592 | n/a | n/a |
| clone-ppo5 | ecosystem | default | 1.335 ± 0.477 | 1.372 ± 0.929 | -0.089 ± 0.007 | -0.195 ± 0.044 | 0.020 ± 0.007 | 0.000 ± 0.000 | 0.900 ± 0.720 | n/a | n/a |
