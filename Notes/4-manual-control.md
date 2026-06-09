# Manual Control

[`scripts/manual_action.py`](../scripts/manual_action.py) runs manually
generated actions through the same single-arm policy action interface used by
DexJoCo evaluation. It supports random actions and sequential control sweeps,
and records the selected simulation camera to an MP4 video.

## Control interface

Single-arm DexJoCo tasks accept a 23-dimensional action:

```text
[target xyz (3), target quaternion wxyz (4), Allegro joint targets (16)]
```

The Allegro values directly target the 16 hand joints. Their limits are read
from the active MuJoCo model.

The Panda arm is different: the task API does not expose seven Panda joint
position targets. It accepts an end-effector target pose, then the task's
operational-space controller converts that pose into Panda actuator torques.
Consequently, the manual sweep covers six arm control axes (`x`, `y`, `z`,
roll, pitch, and yaw) followed by all 16 Allegro joints.

The script currently supports the single-arm tasks:

```text
click_mouse
fold_glasses
hammer_nail
pick_bucket
pinch_tongs
water_plant
```

## Random actions

Random mode generates a new action at every simulation step:

- Target position is sampled around the reset end-effector position.
- Target orientation is sampled as a rotation offset from the reset
  orientation.
- Every Allegro joint target is sampled from its MuJoCo joint range.

Example:

```bash
conda activate dex4lab
cd /home/sadman/Git-Repos/robot-ai/dex_manip/Dex4Lab/third_party/dexjoco

MUJOCO_GL=egl python scripts/manual_action.py \
  --env water_plant \
  --mode random \
  --steps 300 \
  --video-path outputs/manual_water_plant_random.mp4
```

Use `--position-range` and `--rotation-range` to control how far random arm
targets may move from the reset pose:

```bash
MUJOCO_GL=egl python scripts/manual_action.py \
  --env water_plant \
  --mode random \
  --position-range 0.03 \
  --rotation-range 0.15
```

Position range is measured in meters. Rotation range is measured in radians
per rotation-vector axis.

## Sequential sweep

Sweep mode tests one control at a time. Each control follows:

```text
initial -> minimum -> maximum -> initial
```

Before each sweep, the script prints the control name, range, and initial
value. Arm translation and rotation limits come from `--position-range` and
`--rotation-range`. Allegro limits come from the MuJoCo joint definitions.

Example:

```bash
MUJOCO_GL=egl python scripts/manual_action.py \
  --env water_plant \
  --mode sweep \
  --steps-per-segment 10 \
  --video-path outputs/manual_water_plant_sweep.mp4
```

`--steps-per-segment` controls the interpolation resolution for each of the
three parts of a sweep. The default value of 10 produces smooth movement while
keeping the complete sweep below the normal 1000-step task horizon.

## Video options

The default camera is `front`. If the requested camera does not exist, the
script prints the available cameras and records the first one.

```bash
MUJOCO_GL=egl python scripts/manual_action.py \
  --env water_plant \
  --mode sweep \
  --camera wrist \
  --fps 30 \
  --video-path outputs/manual_water_plant_wrist.mp4
```

If `--video-path` is omitted, the output path is:

```text
outputs/manual_<environment>_<mode>.mp4
```

Use `--randomize` for full scene randomization and `--randomize-dynamics` for
dynamics randomization.

## Useful options

```text
--env                  Single-arm task to run
--mode                 random or sweep
--steps                Number of random actions
--steps-per-segment    Interpolation steps per sweep segment
--position-range       Arm target translation offset in meters
--rotation-range       Arm target rotation offset in radians
--camera               Camera observation to record
--video-path           Output MP4 path
--fps                  Output video frame rate
--seed                 Environment and random-action seed
--randomize            Enable scene randomization
--randomize-dynamics   Enable dynamics randomization
```

Run `python scripts/manual_action.py --help` for the complete command-line
reference.

## Verified outputs

The implementation was tested with `water_plant` in both modes. The generated
videos are:

```text
outputs/manual_water_plant_random.mp4
outputs/manual_water_plant_sweep.mp4
```

Both videos were checked as H.264, `640 x 640`, 30 FPS files and visually
inspected to confirm that the arm and Allegro hand move.
