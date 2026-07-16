# Fish Tank RL

A headless 3D multi-agent reinforcement-learning ecosystem with a separate
browser inspection client. Python owns all simulation and training state;
Three.js renders read-only snapshots as minimal point-and-tail agents.

The simulation also has an opt-in continuous ecology mode: food replenishes at a
fixed rate up to saturation, prey reproduce from accumulated meals, and predators
reproduce from accumulated captures. It is disabled by default so existing
episodic RL experiments remain comparable.
`EcologyConfig` can also enable seeded heritable morphology mutation: offspring
inherit bounded max-speed, body-radius, and vision-range multipliers while still
using their species' shared policy.

## Run the live environment

Use one command for both Python and the web viewer:

```bash
npm run viewer -- --prey 24 --predators 4 --food 80
```

Open `http://127.0.0.1:5173`. Blue points are prey, red points are predators,
green points are drifting food, and tail length indicates velocity.

The launcher is also flexible:

```bash
npm run viewer -- \
  --open \
  --sim-port 8765 --viewer-port 5173 \
  --ecology --world-size 60 --prey 48 --predators 8 --food 80
```

You can also pass all existing `viewer_server` options after `--`. The launcher adds its own flags first, then forwards the rest.  
For an example:

```bash
npm run viewer -- \
  --open \
  --replay replays/selected-v1-seed14001.npz \
  --no-loop \
  --send-hz 30
```

To override websocket host/port from the browser side without restarting, load:

```
http://127.0.0.1:5173/?ws=ws://127.0.0.1:8765
```

### Desktop launch (macOS-friendly)

Use one command for a native Mac launch (desktop webview + hidden terminal):

```bash
pip install "fish-tank-rl[desktop]"
npm run desktop -- --prey 24 --predators 4 --food 80
```

If `pywebview` is available, this opens in an embedded app window. Otherwise it
falls back to opening your default browser with both simulator services running in
the same Python process.

#### Finder app bundle (`.app`)

Build a real Finder app wrapper so you can run the simulator from one click:

```bash
./scripts/build_macos_app.sh \
  --app-name FishTankRL \
  --app-title "Fish Tank RL" \
  --args "--prey 24 --predators 4 --food 80" \
  --open
```

`--args` are the launch defaults stored into the app (you can still launch with a
different preset by re-running the command with different args or by calling
`FishTankRL.command` directly).

Optional: add your own Finder icon with `--icon`:

```bash
./scripts/build_macos_app.sh --icon /path/to/FishTankRL.icns --app-name FishTankRL
```

For convenience, `FishTankRL.command` now prefers the bundled app automatically:

```bash
chmod +x FishTankRL.command  # one-time setup
./FishTankRL.command
```

Double-click `FishTankRL.command` to launch from Finder. If an app is built at
`build/FishTankRL.app`, it will open that app; otherwise it falls back to the
terminal launch path above. If you want to pass arguments, run
`./FishTankRL.command --prey 24 --predators 4 --food 80` directly.

Run trained feed-forward or recurrent checkpoints in the same visible environment:

```bash
python -m fish_tank.viewer_server \
  --prey-checkpoint checkpoints/ecosystem/prey-update-000100.pt \
  --predator-checkpoint checkpoints/ecosystem/predator-update-000100.pt
```

Directly running `python -m fish_tank.viewer_server` still works when you only need the Python stream.

Checkpoint inference is deterministic. Selecting a fish exposes its observation,
action, reward, energy, cooldown, and—for GRU checkpoints—the actual actor and
critic hidden vectors. Hidden state is isolated per slot and cleared on death or reset.

Enable the optional long-running ecological mode to replenish food gradually and
let successful prey and predators reproduce into free fixed-capacity slots. A
smaller, denser arena makes births easier to observe:

```bash
python -m fish_tank.viewer_server \
  --ecology --world-size 60 --prey 48 --predators 8 --food 80 \
  --food-spawn-rate 3 \
  --prey-meal-threshold 4 \
  --predator-capture-threshold 2
```

The viewer reports active food, current prey and predator populations, and
cumulative births. Ecology is opt-in so finite RL experiments retain their
original no-birth and immediate-food-replacement behavior.

## Validate

```bash
python -m pytest -q
python -m ruff check fish_tank tests
npm run build
```

## Evaluate baselines

Run deterministic multi-seed evaluations without rendering:

```bash
python -m fish_tank.evaluation --policy random --episodes 5
python -m fish_tank.evaluation --policy heuristic --episodes 5 --output reports/heuristic.json
```

## Train shared PPO policies

Start with prey-only foraging, then resume that prey checkpoint when predators
are introduced:

```bash
python -m fish_tank.train \
  --stage foraging --environments 8 --backend process \
  --updates 100 --horizon 256 --checkpoint-directory checkpoints/foraging

python -m fish_tank.train \
  --stage ecosystem --environments 8 --backend process \
  --updates 100 --horizon 256 \
  --prey-checkpoint checkpoints/foraging/prey-update-000100.pt \
  --checkpoint-directory checkpoints/ecosystem
```

The trainer uses separate shared prey and predator actors, compact centralized
critics, clipped PPO, GAE, individual-death masks, selective episode resets,
unique environment seeds, and atomic resumable checkpoints.
Checkpoints include the complete environment, PPO, architecture, freeze, seed,
and resume configuration. Use `--observation-noise-std 0.03` to train a policy
with continuous-feature sensor noise; masks, types, and binary flags remain exact.

For a predator-only encounter-density curriculum, freeze the pretrained prey and
temporarily reduce the arena before joint default-world fine-tuning:

```bash
python -m fish_tank.train \
  --stage ecosystem --freeze-prey --world-size 50 \
  --prey-checkpoint checkpoints/foraging/prey-update-000100.pt \
  --checkpoint-directory checkpoints/predator-pretraining
```

Enable continuous food spawning and reproduction for ecology-aware headless
training. Population slots remain bounded by the configured capacity:

```bash
python -m fish_tank.train \
  --stage ecosystem --backend process --ecology \
  --food-spawn-rate 2.0 --prey-meal-threshold 4 \
  --predator-capture-threshold 2 \
  --checkpoint-directory checkpoints/ecology
```

Training metrics include births plus mean and final alive population counts for
both species, alongside food, capture, attack, reward, and PPO statistics.

## Record and replay

`TrajectoryRecorder` writes versioned compressed `.npz` files without pickle and
can verify every recorded outcome by replaying the stored actions. Stream one to
the same browser viewer with:

```bash
python -m fish_tank.record replays/episode.npz --policy heuristic --episode-seconds 30
python -m fish_tank.record replays/trained.npz --policy checkpoint \
  --prey-checkpoint checkpoints/ecosystem/prey-update-000100.pt \
  --predator-checkpoint checkpoints/ecosystem/predator-update-000100.pt
python -m fish_tank.viewer_server --replay replays/episode.npz --send-hz 30
```

Ecological recordings additionally preserve food occupancy, reproduction
reserves, the food-spawn accumulator, birth counters, and population frames;
deterministic verification checks hidden ecological state as well as visible
outcomes.

The rollout API includes serial and persistent multiprocessing vector
environments in `fish_tank.vector_env`. Both return fixed batched observation,
reward, alive, per-agent death, and episode-terminal arrays for PPO collection.

Benchmark the same headless hot path used for rollout collection:

```bash
python -m fish_tank.benchmark --steps 1000
python -m fish_tank.benchmark --prey 96 --predators 16 --food 120 --steps 500
```

Profile the recurrent PPO update at the default 24-live/128-capacity prey
configuration:

```bash
python -m fish_tank.recurrent_benchmark
```

The authoritative requirements and research success criteria are in
[`docs/design.md`](docs/design.md). The reasoning, rejected alternatives,
experimental evidence, and open questions are kept in the living
[`docs/decision-notebook.md`](docs/decision-notebook.md).
