# Manual Control

[`scripts/manual_action.py`](../scripts/manual_action.py) runs manually
generated actions through the same single-arm policy action interface used by
DexJoCo evaluation. It supports random actions and sequential control sweeps,
and records the selected simulation camera to an MP4 video.

## Control interface

Single-arm DexJoCo tasks accept a 23-dimensional action:

```text
[target xyz (3), target quaternion wxyz (4), Allegro-compatible hand targets (16)]
```

With `--hand allegro`, the final values directly target the 16 Allegro joints.
With `--hand craft`, `water_plant` maps them to CRAFT's 15 actuators while
preserving the same policy-facing action shape.

The Panda arm is different: the task API does not expose seven Panda joint
position targets. It accepts an end-effector target pose, then the task's
operational-space controller converts that pose into Panda actuator torques.
Consequently, the manual sweep covers six arm control axes (`x`, `y`, `z`,
roll, pitch, and yaw) followed by all 16 hand-interface controls.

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
  --hand craft \
  --mode sweep \
  --steps-per-segment 10 \
  --video-path outputs/manual_water_plant_craft_sweep.mp4
```

`--steps-per-segment` controls the interpolation resolution for each of the
three parts of a sweep. The default value of 10 produces smooth movement while
keeping the complete sweep below the normal 1000-step task horizon.

CRAFT is currently available only for `water_plant`. Its printed controls
make the compatibility mapping visible: ring and pinky move together, and
each coupled medial/distal actuator is represented by two policy inputs whose
average becomes the physical CRAFT target.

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
outputs/manual_<environment>_<hand>_<mode>.mp4
```

Use `--randomize` for full scene randomization and `--randomize-dynamics` for
dynamics randomization.

## Useful options

```text
--env                  Single-arm task to run
--hand                 allegro or craft; craft currently requires water_plant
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

The implementation was tested with both hands in `water_plant`. Example
generated videos are:

```text
outputs/manual_water_plant_allegro_random.mp4
outputs/manual_water_plant_craft_aligned_front_final.mp4
outputs/manual_water_plant_craft_aligned_wrist_final.mp4
```

Both videos were checked as H.264, `640 x 640`, 30 FPS files and visually
inspected to confirm that the arm and selected hand are attached and move.
The aligned CRAFT videos use the Allegro-palm / CRAFT-finger hybrid mount
described in [`5-arm-hand-model.md`](5-arm-hand-model.md).
