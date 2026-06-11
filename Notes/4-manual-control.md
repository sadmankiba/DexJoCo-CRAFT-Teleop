# Manual Control

[`scripts/manual_action.py`](../scripts/manual_action.py) runs manually
generated actions through the same single-arm policy action interface used by
DexJoCo evaluation. It supports random actions, sequential control sweeps, and
scripted hand poses, and records the selected simulation camera to an MP4
video.

## Control interface

Single-arm DexJoCo tasks accept a 23-dimensional action:

```text
[target xyz (3), target quaternion wxyz (4), Allegro-compatible hand targets (16)]
```

With `--hand allegro`, the final values directly target the 16 Allegro joints.
With `--hand craft`, the selected single-arm task maps them to CRAFT's 15
actuators while preserving the same policy-facing action shape. In both cases, manual actions
use Allegro control ranges. The CRAFT environment normalizes those values
within the Allegro ranges and denormalizes them into CRAFT actuator ranges.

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
- Every Allegro joint target is sampled from the Allegro control range
  constants shared with the hand conversion code.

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
`--rotation-range`. Allegro limits come from the fixed control range constants
in `hand_models.py`, which tests verify against the source MuJoCo XML.

Example:

```bash
MUJOCO_GL=egl python scripts/manual_action.py \
  --env water_plant \
  --hand craft \
  --mode sweep \
  --steps-per-segment 10 \
  --overlay-control-values \
  --video-path outputs/manual_water_plant_craft_sweep.mp4
```

`--steps-per-segment` controls the interpolation resolution for each of the
three parts of a sweep. The default value of 10 produces smooth movement while
keeping the complete sweep below the normal 1000-step task horizon.

CRAFT is available for every single-arm task listed above. The script still
prints and sweeps the Allegro-compatible controls. In a CRAFT environment,
ring and pinky move together, while each Allegro medial control becomes the
physical CRAFT coupled medial-distal target. Allegro distal predictions are
ignored for that coupled CRAFT actuator to reduce over-curling. Non-thumb
sideways controls use one tenth of CRAFT's physical XML range, and non-thumb
coupled medial-distal controls use 75% of the physical range. The CRAFT thumb
keeps broad physical limits in the compatibility mapping, with `thumb_mcp`
starting from Allegro `thj0`'s lower value to avoid a fully tucked reset pose.
The composed CRAFT model also uses Allegro-compatible first-two thumb axes,
pivot spacing, and home pose, so `thj0` and `thj1` sweeps exercise
corresponding CRAFT thumb motions.

## Scripted hand poses

The `curl`, `spread`, `beautiful`, and `victory` modes gradually move the hand
from its reset state to a named pose, then hold it. The Panda target pose stays
fixed. Pose targets are defined as percentages of Allegro's 16 control ranges,
so the same command works with either physical hand:

```bash
MUJOCO_GL=egl python scripts/manual_action.py \
  --env hammer_nail \
  --hand craft \
  --mode victory \
  --pose-transition-steps 60 \
  --pose-hold-steps 210
```

`beautiful` is a pinch-like pose inspired by the CRAFT pose demo. `curl`
fully flexes every digit, `spread` abducts the open fingers, and `victory`
keeps index and middle open while curling ring and thumb.

The CRAFT compatibility mapping duplicates Allegro's ring controls to both
CRAFT ring and pinky. Consequently, CRAFT ring and pinky cannot spread
independently in `spread`, and both curl together in `victory`. The CRAFT thumb
uses the Allegro-aligned thumb axes and normalized control mapping described in
the arm-hand model note. Its link lengths and contact geometry still differ
from Allegro, so the `beautiful` pinch is a close motion match rather than an
identical fingertip contact pose.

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

Add `--overlay-control-values` to draw per-frame hand target values on the
saved video. Allegro runs show the 16 policy-space controls in a table. CRAFT
runs show that same Allegro-space target table followed by the mapped CRAFT
actuator table.

If `--video-path` is omitted, the output path is:

```text
outputs/manual_<environment>_<hand>_<mode>.mp4
```

Use `--randomize` for full scene randomization and `--randomize-dynamics` for
dynamics randomization.

## Useful options

```text
--env                  Single-arm task to run
--hand                 allegro or craft
--mode                 random, sweep, beautiful, curl, spread, or victory
--steps                Number of random actions
--steps-per-segment    Interpolation steps per sweep segment
--pose-transition-steps  Interpolation steps before a scripted pose
--pose-hold-steps        Steps to hold a scripted pose
--position-range       Arm target translation offset in meters
--rotation-range       Arm target rotation offset in radians
--camera               Camera observation to record
--video-path           Output MP4 path
--fps                  Output video frame rate
--overlay-control-values  Draw Allegro/CRAFT hand control tables on the video
--seed                 Environment and random-action seed
--randomize            Enable scene randomization
--randomize-dynamics   Enable dynamics randomization
```

Run `python scripts/manual_action.py --help` for the complete command-line
reference.
