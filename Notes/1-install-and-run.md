# Install and Run

DexJoCo is set up using two Conda environments:

- `dex4lab` runs the DexJoCo simulator and OpenPI websocket client. It also
  remains the environment for robosuite, robomimic, and
  hand-hamer-vision-teleop.
- `dexjoco-openpi` runs the OpenPI policy server. OpenPI has strict JAX, Torch,
  Transformers, and CUDA package requirements, so keeping it isolated avoids
  changing the working robotics stack in `dex4lab`.

The commands below assume the repository is located at:

```bash
export DEXJOCO_ROOT=/home/sadman/Git-Repos/robot-ai/dex_manip/Dex4Lab/third_party/dexjoco
cd "$DEXJOCO_ROOT"
```

## Install DexJoCo in dex4lab

The existing `dex4lab` environment already contains the main robotics and
vision dependencies. Install only the additional packages required by DexJoCo:

```bash
conda activate dex4lab

python -m pip install \
  "av>=15,<17" \
  "zarr==2.18.7" \
  "numcodecs<0.16" \
  "tyro>=0.9.5" \
  "dm-robotics-transformations>=0.10.0" \
  "dm-tree>=0.1.8" \
  "websockets>=11" \
  "msgpack>=1.0.5" \
  "tree==0.2.4"

python -m pip install --no-deps \
  -e ./dexjoco \
  -e ./openpi/packages/openpi-client
```

Using `--no-deps` for the editable packages prevents pip from downgrading or
replacing packages already used by robosuite, robomimic, and HaMeR.

The verified core versions in `dex4lab` are:

```text
Python      3.11
NumPy       2.4.6
MuJoCo      3.9.0
Gymnasium   1.3.0
Torch       2.11.0+cu128
```

## Install the OpenPI server environment

Create a separate environment for OpenPI:

```bash
/home/sadman/miniforge3/bin/conda create -y \
  -n dexjoco-openpi \
  -c conda-forge \
  python=3.11 pip git git-lfs "ffmpeg>=7"

conda activate dexjoco-openpi
cd "$DEXJOCO_ROOT/openpi"

python -m pip install -e . -e ./packages/openpi-client

# OpenPI only needs the LeRobot dataset interface. Installing without its
# dependencies avoids conflicts with OpenPI's pinned packages.
python -m pip install lerobot --no-deps
```

The policy server uses JAX for the downloaded DexJoCo checkpoint. Verify that
JAX sees the GPU:

```bash
python - <<'PY'
import jax
print(jax.devices())
PY
```

The output should contain a CUDA device, for example `CudaDevice(id=0)`.

## Download a model checkpoint

The complete `DexJoCo/DexJoCo-Pi05` repository is approximately 245 GB because
it contains every task, randomized variants, base checkpoints, and training
state. The following command downloads only the published `water_plant`
evaluation weights and excludes optimizer/training state. This requires about
6.3 GB.

```bash
cd "$DEXJOCO_ROOT"
mkdir -p checkpoints

export HF_CLI=/home/sadman/miniconda/bin/hf

# Authenticate once if the CLI is not already logged in.
"$HF_CLI" auth whoami || "$HF_CLI" auth login

"$HF_CLI" download DexJoCo/DexJoCo-Pi05 \
  --include "pi05_dexjoco_ckpt/water_plant/**" \
  --exclude "pi05_dexjoco_ckpt/water_plant/train_state/**" \
  --local-dir checkpoints/DexJoCo-Pi05
```

The resulting checkpoint directory is:

```text
checkpoints/DexJoCo-Pi05/pi05_dexjoco_ckpt/water_plant
```

Use the same include/exclude pattern with another task name to download a
different evaluation checkpoint.

## Run policy evaluation

Policy evaluation has two processes: the OpenPI policy server and the DexJoCo
simulator client.

### 1. Start the OpenPI policy server

Run this from one terminal:

```bash
conda activate dexjoco-openpi
cd "$DEXJOCO_ROOT/openpi"

XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 CUDA_VISIBLE_DEVICES=0 \
python scripts/serve_policy.py \
  --port=8000 \
  policy:checkpoint \
  --policy.config water_plant \
  --policy.dir ../checkpoints/DexJoCo-Pi05/pi05_dexjoco_ckpt/water_plant
```

Wait until the server prints:

```text
server listening on 0.0.0.0:8000
```

The first inference request performs JAX compilation and can take around 25
seconds. On the tested RTX 5090, subsequent requests took approximately 0.07
seconds.

### 2. Run the DexJoCo evaluation client

Run this from a second terminal:

```bash
conda activate dex4lab
cd "$DEXJOCO_ROOT"

MUJOCO_GL=egl dexjoco-openpi-eval \
  --config ./configs/rand_obj/water_plant.yaml \
  --seed 0 \
  --port 8000 \
  --episodes 1 \
  --render-mode rgb_array
```

Increase `--episodes` for a full evaluation. Videos and success markers are
written to the output directory reported by the command. Use
`--output PATH` to choose it explicitly.

For full scene randomization:

```bash
MUJOCO_GL=egl dexjoco-openpi-eval \
  --config ./configs/rand_full/water_plant.yaml \
  --seed 0 \
  --port 8000 \
  --episodes 1 \
  --rand-full \
  --render-mode rgb_array
```

This requires the matching `pi05_dexjoco_rand_full_ckpt/water_plant`
checkpoint.

## Simulator smoke tests

Test all DexJoCo environments with headless rendering:

```bash
conda activate dex4lab
cd "$DEXJOCO_ROOT"
MUJOCO_GL=egl python scripts/test_headless_envs.py
```

This runs 100 simulation steps per task and writes videos under
`test_headless_videos/`.

For a faster `water_plant` check without writing video:

```bash
MUJOCO_GL=egl python - <<'PY'
import numpy as np
from dexjoco.tasks.mappings import CONFIG_MAPPING

config = CONFIG_MAPPING["water_plant"]()
env = config.get_environment(policy_mode=True, render_mode="rgb_array")
obs, _ = env.reset(seed=0)
for _ in range(10):
    obs, reward, terminated, truncated, info = env.step(
        np.zeros(23, dtype=np.float32)
    )
env.close()
print("water_plant 10-step rollout: OK")
PY
```

## Compatibility checks

After changing packages, these short checks confirm that the shared `dex4lab`
environment still works:

```bash
conda activate dex4lab

MUJOCO_GL=egl python - <<'PY'
import robosuite

env = robosuite.make(
    "Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
)
env.reset()
env.step([0.0] * env.action_dim)
env.close()
print("robosuite Lift reset and step: OK")
PY

cd "$DEXJOCO_ROOT/../hand-hamer-vision-teleop"
MUJOCO_GL=egl python -m pytest -q test/test_craft_mujoco_sim.py

cd "$DEXJOCO_ROOT/../robomimic"
python - <<'PY'
from robomimic.config import config_factory

config_factory("bc")
config_factory("iql")
print("robomimic configuration loading: OK")
PY
```

`pip check` in `dex4lab` may report pre-existing version disagreements between
robomimic, diffusers, Hugging Face Hub, pyrender, and PyOpenGL. The checks above
exercise the actual code paths used by these repositories.

## Useful paths

```text
DexJoCo simulator environment:
  /home/sadman/miniforge3/envs/dex4lab

OpenPI policy server environment:
  /home/sadman/miniforge3/envs/dexjoco-openpi

Downloaded water_plant checkpoint:
  checkpoints/DexJoCo-Pi05/pi05_dexjoco_ckpt/water_plant

Evaluation configuration:
  configs/rand_obj/water_plant.yaml
```
