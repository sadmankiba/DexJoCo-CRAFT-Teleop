# Evaluation

DexJoCo policy evaluation runs as two separate processes:

1. The OpenPI server loads a policy checkpoint and performs inference.
2. The DexJoCo evaluation client runs the MuJoCo environment, sends
   observations to the server, executes returned actions, and records results.

Keeping these processes separate allows the simulator to run in `dex4lab`
while the policy server uses the isolated `dexjoco-openpi` environment.

## Starting an evaluation

First, start the OpenPI policy server:

```bash
conda activate dexjoco-openpi
cd openpi

python scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config water_plant \
  --policy.dir ../checkpoints/DexJoCo-Pi05/pi05_dexjoco_ckpt/water_plant
```

Then run the evaluation client from another terminal:

```bash
conda activate dex4lab

MUJOCO_GL=egl dexjoco-openpi-eval \
  --config ./configs/rand_obj/water_plant.yaml \
  --port 8000 \
  --episodes 1
```

To evaluate the same Allegro-trained policy with the CRAFT hand:

```bash
MUJOCO_GL=egl dexjoco-openpi-eval \
  --config ./configs/rand_obj/water_plant.yaml \
  --port 8000 \
  --episodes 1 \
  --hand craft
```

To show per-frame finger control values in the saved front-camera video, add:

```bash
--overlay-control-values
```

For Allegro runs, the overlay shows four joint targets per finger plus their
control-range percentage. For CRAFT runs, it first shows the Allegro-space
policy prediction, then the mapped CRAFT targets.

CRAFT evaluation is accepted for all single-arm tasks. The policy still
receives Allegro-compatible observations and predicts the same Allegro-space
actions. `DexJoCoOpenPIEnv` selects the physical hand during environment
construction, and each task maps policy actions to CRAFT controls in `step()`.
For the multi-task checkpoint, combine `--hand craft` with
`--pad-state-dim46` as shown in the multi-task section below.

[`scripts/evaluate_pi05.bash`](../scripts/evaluate_pi05.bash) contains command
templates for all tasks and randomization variants.

## Multi-task checkpoint

The published multi-task checkpoint uses one policy for every DexJoCo task.
Download its inference files without training state:

```bash
hf download DexJoCo/DexJoCo-Pi05 \
  --include "pi05_dexjoco_multi_task/**" \
  --exclude "pi05_dexjoco_multi_task/train_state/**" \
  --local-dir checkpoints/DexJoCo-Pi05
```

Serve it with the OpenPI `multi_task` policy config:

```bash
cd openpi

XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 CUDA_VISIBLE_DEVICES=0 \
python scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config multi_task \
  --policy.dir ../checkpoints/DexJoCo-Pi05/pi05_dexjoco_multi_task
```

Use task files from `configs/multi_task/` and pass `--pad-state-dim46`:

```bash
MUJOCO_GL=egl dexjoco-openpi-eval \
  --config configs/multi_task/hammer_nail.yaml \
  --port 8000 \
  --episodes 1 \
  --hand allegro \
  --pad-state-dim46
```

The multi-task model uses the unified 46-value state and 44-value action
layout. For single-arm tasks, the evaluator pads the state to 46 values and
uses the first arm's predicted action. The multi-task YAML files also map the
single wrist observation to both wrist-image inputs expected by the policy.

## Client entry path

`dexjoco-openpi-eval` is registered as a console command in
[`dexjoco/pyproject.toml`](../dexjoco/pyproject.toml):

```toml
dexjoco-openpi-eval = "dexjoco_openpi_client.cli.evaluate:main"
```

The command passes through these modules:

```text
dexjoco-openpi-eval
  -> dexjoco_openpi_client/cli/evaluate.py
  -> dexjoco_openpi_client/eval_dexjoco_openpi.py
  -> dexjoco_openpi_client/dexjoco_openpi_env.py
  -> task config and MuJoCo environment
```

[`cli/evaluate.py`](../dexjoco/dexjoco_openpi_client/cli/evaluate.py) is a
small command-line entry point. It clears proxy variables, then uses `tyro` to
turn command-line options into arguments for the main evaluation function.

## Main evaluation loop

Most evaluation behavior is implemented in
[`eval_dexjoco_openpi.py`](../dexjoco/dexjoco_openpi_client/eval_dexjoco_openpi.py).
Its `main()` function:

- Reads the selected YAML configuration.
- Creates the corresponding DexJoCo environment.
- Starts a separate inference worker process.
- Runs the simulator control loop.
- Records camera videos and success-rate files.

The YAML configuration supplies the task name, camera mapping, language prompt,
and robot type. For example,
[`configs/rand_obj/water_plant.yaml`](../configs/rand_obj/water_plant.yaml)
maps the policy's `base` and `wrist` image inputs to DexJoCo camera
observations.

### Observation and action flow

The simulator and inference worker communicate through multiprocessing queues:

```text
MuJoCo observation
  -> observation queue
  -> inference worker
  -> websocket policy client
  -> OpenPI policy server
  -> predicted action chunk
  -> action queue
  -> timestamped action buffer
  -> MuJoCo environment
```

The OpenPI policy returns a chunk of 30 future actions rather than one action.
The control loop executes actions from this buffer while requesting a new
prediction before the buffer becomes empty. `--replan-ratio` controls when the
next request is sent.

When a newly predicted action chunk overlaps with buffered actions,
`receive_actions()` blends them to reduce sudden changes. Arm translations and
hand joints use linear interpolation; rotations use interpolation on SO(3).
If no predicted action is available, the environment wrapper sends a hold-pose
action through `stay()`.

## Environment adapter

[`dexjoco_openpi_env.py`](../dexjoco/dexjoco_openpi_client/dexjoco_openpi_env.py)
contains `DexJoCoOpenPIEnv`, which translates between the simulator and OpenPI.

For observations, it:

- Creates the task environment through `dexjoco.tasks.CONFIG_MAPPING`.
- Resizes policy camera images to `224 x 224`.
- Exposes robot state and the language prompt to OpenPI.
- Keeps original-resolution images for evaluation videos.

For actions, it:

- Accepts OpenPI actions in `[position, rotation-vector, hand-joints]` format.
- Converts rotation vectors to quaternions.
- Reorders single-arm or dual-arm actions into the format expected by the
  DexJoCo environment.
- Tracks terminal and success state reported by the task.

Task-specific environment construction begins in
[`dexjoco/tasks/mappings.py`](../dexjoco/tasks/mappings.py). Each mapping points
to a task configuration whose `get_environment()` method assembles the base
MuJoCo environment and policy wrappers.

## Policy server path

The server starts in
[`openpi/scripts/serve_policy.py`](../openpi/scripts/serve_policy.py). It loads
the selected training configuration and checkpoint, then creates a websocket
server.

The transport path is:

```text
openpi_client/websocket_client_policy.py
  <-> websocket
  <-> openpi/serving/websocket_policy_server.py
  -> loaded OpenPI policy
```

Observations and actions are serialized with MessagePack. The server also
returns inference timing information with each response.

## Evaluation outputs

By default, outputs are written under:

```text
outputs/<task>[_rand_full]_seed<seed>/
```

CRAFT runs add a hand suffix:

```text
outputs/water_plant_craft[_rand_full]_seed<seed>/
```

Each episode receives a directory ending in `_success` or `_failure` and
contains one video per configured camera. After all episodes finish, the
evaluation writes a success-rate marker such as:

```text
success_rate_3_5.txt
```

Use `--output PATH` to select another output directory. For the iPad unlock
task, episode directory names can also include the digits pressed by the
policy.

## Useful options

- `--config`: Task evaluation YAML.
- `--episodes`: Number of episodes to run.
- `--seed`: Simulator and evaluation seed.
- `--port` / `--host`: OpenPI websocket server address.
- `--render-mode rgb_array`: Headless rendering and video recording.
- `--render-mode human`: Interactive window rendering.
- `--hand allegro|craft`: Select the physical hand for a single-arm task.
- `--overlay-control-values`: Draw finger control tables on the saved
  front-camera video.
- `--rand-full`: Enable full visual randomization.
- `--randomize-dynamics`: Enable dynamics randomization.
- `--replan-ratio`: Request another action chunk when the remaining buffer
  falls below this fraction of the 30-action horizon.
