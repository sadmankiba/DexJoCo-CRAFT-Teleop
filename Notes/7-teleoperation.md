# Teleoperation

DexJoCo teleoperation converts a human wrist pose and hand motion into the
same end-effector pose and hand-joint targets consumed by the task's MuJoCo
environment. The current implementation uses:

- A Vive tracker and OpenVR for wrist/arm motion.
- Rokoko hand keypoints and GeoRT retargeting for Allegro hand motion.
- UDP to connect the external tracking and retargeting processes to DexJoCo.
- The same task-level operational-space controller used during policy
  evaluation.

An important distinction is that the current arm teleoperation path is not
camera-based inside DexJoCo. The Vive bridge sends an already estimated
tracker pose. Simulated wrist-camera images are displayed and recorded, but
they do not currently produce the arm control target.

## Main files

| File | Role |
| --- | --- |
| [`scripts/record_demos_zarr.py`](../scripts/record_demos_zarr.py) | Runs interactive collection, records successful episodes, actions, states, and videos. |
| [`dexjoco/tasks/mappings.py`](../dexjoco/dexjoco/tasks/mappings.py) | Maps a task name to its task configuration. |
| `dexjoco/tasks/<task>/config.py` | Constructs the raw task and selects teleoperation or policy wrappers. |
| [`dexjoco/tasks/sim_teleop.py`](../dexjoco/dexjoco/tasks/sim_teleop.py) | Receives UDP data and converts tracking input into task actions. |
| [`dexjoco/tasks/policy_wrappers.py`](../dexjoco/dexjoco/tasks/policy_wrappers.py) | Adapts policy actions instead of human tracking input. |
| [`dexjoco/tasks/obs_adapters.py`](../dexjoco/dexjoco/tasks/obs_adapters.py) | Flattens selected task state fields and exposes camera observations. |
| `dexjoco/sim/envs/panda_*_env.py` | Applies target poses and hand targets in MuJoCo. |
| [`dexjoco/sim/controllers/opspace.py`](../dexjoco/dexjoco/sim/controllers/opspace.py) | Converts end-effector targets into Panda joint torques. |
| [`teleoperation/vive_bridge/send_vive_pose.py`](../teleoperation/vive_bridge/send_vive_pose.py) | Reads OpenVR tracker poses and publishes them over UDP. |
| [`teleoperation/rokoko/`](../teleoperation/rokoko) | Parses Rokoko packets and publishes canonicalized hand keypoints. |
| [`teleoperation/GeoRT/`](../teleoperation/GeoRT) | Retargets human keypoints to Allegro joint targets. |
| [`dexjoco/tasks/hamer_teleop.py`](../dexjoco/dexjoco/tasks/hamer_teleop.py) | Runs HaMeR on camera/video frames and produces a direct CRAFT teleop action for water_plant. |

## Where teleoperation and policy control branch

Every task configuration contains the main branch:

```python
env = Panda...GymEnv(...)
if policy_mode:
    env = SingleArmPolicyWrapper(env)       # or DualArmPolicyWrapper
else:
    env = SingleArmViveHandTeleopWrapper(env, self.teleop)
env = DexjocoObsAdapter(env, proprio_keys=self.proprio_keys)
```

For example, this appears in
[`water_plant/config.py`](../dexjoco/dexjoco/tasks/water_plant/config.py).
Interactive collection calls `get_environment()` without `policy_mode`, so it
defaults to teleoperation. Evaluation and automated scripts explicitly use
`policy_mode=True`.

The two paths differ mainly in how they produce task actions:

| Teleoperation | Policy control |
| --- | --- |
| Reads continuously updated UDP tracker and hand data. | Reads actions predicted by an OpenPI policy server or another caller. |
| Calibrates tracker motion relative to the current simulated end effector. | Receives an absolute target pose from the policy adapter. |
| Produces actions locally at each simulator step. | May receive and blend chunks of future actions. |
| Enabled interactively with `;`; `R` requests a manual reset. | Runs without the interactive teleoperation wrapper. |

Both paths eventually call the same raw environment `step()` and therefore
share the MuJoCo operational-space controller, actuator model, contacts, and
task success logic.

## End-to-end teleoperation path

The complete single-arm path is:

```text
Vive/OpenVR tracker
  -> 3x4 float64 pose over UDP :5012
  -> SingleArmViveHandTeleopWrapper._recv_vive_loop()
  -> relative tracker transform
  -> absolute simulated end-effector target [xyz, quaternion_wxyz] (7)

Rokoko Studio
  -> 21 human hand joints
  -> canonicalized keypoints (21, 3) float32
  -> GeoRT retargeting
  -> Allegro joint targets (16) float64 over UDP :5014
  -> SingleArmViveHandTeleopWrapper._recv_hand_loop()

pose target (7) + hand target (16)
  -> task action (23)
  -> raw MuJoCo environment.step()
  -> operational-space Panda torques + hand actuator targets
  -> MuJoCo simulation
```

For bimanual tasks, one UDP tracker packet can contain two poses. Right and
left hand targets arrive separately:

```text
tracker poses: :5012
right hand:    :5014
left hand:     :5016
```

## Wrist pose transformation

The Vive bridge reads `mDeviceToAbsoluteTracking` from OpenVR and sends:

```text
single arm:  (3, 4) float64 = 12 values = 96 bytes
bimanual:    two packed (3, 4) poses = 24 values = 192 bytes
```

`sim_teleop.py` expands each `3 x 4` pose into a homogeneous `4 x 4`
transform. When the operator presses `;`, the wrapper waits two seconds and
captures:

```text
T_tracker_start: tracker pose at teleoperation enable time, shape (4, 4)
T_ee_start:      simulated end-effector pose at enable time, shape (4, 4)
```

At each step it computes:

```text
T_tracker_delta = inverse(T_tracker_start) @ T_tracker_now
T_tracker_delta.translation *= pose_scale
T_ee_target = T_ee_start @ T_tracker_delta
```

Only translation is scaled. Rotation follows the tracker delta directly.
`pose_scale` is configured per task, usually `1.5` or `2.0`.

The resulting target is converted to:

```text
[x, y, z, qw, qx, qy, qz]  # shape (7,), float64
```

This relative calibration avoids requiring the tracker and simulated hand to
share a global origin. It does assume that the operator aligns the physical
tracker orientation with the simulated hand before enabling teleoperation.

If teleoperation is disabled or a valid delta cannot be produced, the wrapper
uses `get_end_effector_pose_matrix()` and holds the current simulated pose.

## Hand tracking and retargeting

The default hand path has two transformations outside the simulator wrapper.

### Rokoko to canonical hand keypoints

The Rokoko bridge extracts 21 joint positions:

```text
wrist/base + 4 joints for each of thumb, index, middle, ring, and little
shape: (21, 3), dtype: float32
```

`hand_to_canonical()` constructs a hand-local coordinate frame from the wrist,
middle, index, and ring keypoints. It transforms all keypoints into that frame
so GeoRT receives hand articulation without dependence on the global Rokoko
position and orientation.

The canonical keypoints are sent to GeoRT on port `5013` for the right hand
and `5015` for the left hand.

### GeoRT to Allegro targets

GeoRT's `GeoRTRetargetingModel.forward()`:

1. Selects the configured human keypoints.
2. Runs the learned inverse-kinematics model.
3. Unnormalizes the prediction using robot joint limits.
4. Returns joint positions in the configured Allegro joint order.

The result is a 16-value Allegro target vector. The right-hand process sends
it to port `5014`; the left-hand process sends it to `5016`. The teleoperation
wrapper reads the binary payload as `float64`, keeps the first 16 values, and
zero-pads shorter packets.

For single-arm tasks:

```text
latest_allegro_angles: shape (16,), dtype float64
```

For bimanual tasks:

```text
latest_allegro_angles_right: shape (16,), dtype float64
latest_allegro_angles_left:  shape (16,), dtype float64
```

When CRAFT is selected in a supported single-arm environment, this remains a
16-value Allegro-compatible interface. The raw environment maps those targets
to CRAFT controls through `SingleArmHand`.

The new HaMeR teleoperation path is different: it uses camera/video frames,
HaMeR wrist pose prediction, and the HaMeR-to-CRAFT adapter from
`hand-hamer-vision-teleop`. For the current DexJoCo implementation, the
HaMeR branch is enabled for supported single-arm tasks with `hand='craft'`,
and it emits a direct 15-value CRAFT command block instead of the 16-value
Allegro compatibility block.

## Task action formats

### Single arm

The teleoperation wrapper outputs:

```text
np.ndarray shape (23,), float64
[target_position_xyz (3), target_quaternion_wxyz (4), hand_targets (16)]
```

`SingleArmPolicyWrapper` exposes exactly the same raw task format. OpenPI
internally uses a 22-value representation with a 3-value rotation vector, but
`DexJoCoOpenPIEnv` converts that rotation vector to a 4-value quaternion before
calling the task.

### Bimanual

The teleoperation wrapper outputs:

```python
{
    "right": np.ndarray(shape=(23,)),
    "left": np.ndarray(shape=(23,)),
}
```

`DualArmPolicyWrapper` instead accepts a flat 46-value policy action:

```text
[right_pose_7, left_pose_7, right_hand_16, left_hand_16]
```

and converts it to the same right/left dictionary consumed by the raw task.
When demonstrations are stored, the dictionary is flattened as:

```text
[right_pose_7, right_hand_16, left_pose_7, left_hand_16]  # shape (46,)
```

The recorder also saves quaternion actions as rotation-vector actions:

```text
single arm: (23,) quaternion action -> (22,) rotation-vector action
bimanual:   (46,) quaternion action -> (44,) rotation-vector action
```

### HaMeR teleoperation action shape

The HaMeR wrapper keeps the arm pose in the same 7-value format but writes a
direct CRAFT hand block:

```text
np.ndarray shape (22,), float64
[target_position_xyz (3), target_quaternion_wxyz (4), CRAFT hand targets (15)]
```

Supported single-arm environments recognize that shorter direct-CRAFT block
through `SingleArmHand.apply_action()` when `hand='craft'`.
The existing Vive/Rokoko teleoperation path still uses the 23-value
Allegro-compatible action.

## Applying the action in MuJoCo

The raw task environment splits the action into an arm pose and hand targets.
For each control step:

1. Target position and quaternion are written to MuJoCo mocap pose arrays.
2. `opspace()` compares the current end-effector site pose with that target.
3. It computes position/orientation PD errors, Jacobians, task-space inertia,
   null-space posture control, and gravity compensation.
4. It returns seven Panda actuator torques.
5. Hand targets are written to the Allegro actuators, or mapped to CRAFT
   actuators by `SingleArmHand`.
6. MuJoCo advances for the configured number of physics substeps.

Thus neither teleoperation nor policy control directly supplies Panda joint
positions or torques. Both supply an absolute end-effector pose target.

## Collection loop and saved actions

`record_demos_zarr.py` creates the teleoperation environment and repeatedly
passes a zero placeholder action to `env.step()`. The teleoperation wrapper
replaces it with the current tracker/hand action and returns the actual action
in:

```python
info["intervene_action"]
```

The recorder stores that actual action rather than the placeholder. Successful
episodes are saved as Zarr arrays and camera videos. `DexjocoObsAdapter`
flattens the task's selected state fields; the robot portion is normally:

```text
single arm: tcp_pose (7) + hand state (16) = 23 robot values
bimanual:   two tcp poses (14) + two hand states (32) = 46 robot values
```

Task object poses and other task-specific values make the complete stored state
larger. RGB wrist and scene cameras remain separate observation arrays.

## Current behavior and limitations

- The UDP messages contain no timestamp, sequence number, confidence, or
  explicit schema/version. The wrapper always uses the latest successfully
  received sample.
- Tracker and hand receive loops run in daemon threads and protect shared
  arrays with locks. They do not synchronize tracker and hand samples to the
  same capture time.
- When intervention is disabled, the arm target holds its current pose. Hand
  targets come from the caller's action; the collection script supplies zeros,
  so this is not a general hand-pose hold mechanism.
- The teleoperation wrapper inherits the raw environment action space, but the
  collector mainly uses that space to obtain the placeholder action shape.
  The wrapper-generated action contains absolute poses and is returned through
  `info["intervene_action"]`.
- Input validation is intentionally permissive: malformed or missing UDP
  packets are skipped, and short hand packets are zero-padded. A deployment
  that needs stronger safety should add range, freshness, and confidence
  checks.

## Adding a new teleoperation path

The least invasive design is to preserve DexJoCo's existing task-action
contract and replace only the upstream source.

### New wrist or arm tracker

For a pure vision-based wrist tracker, implement a process or module that:

1. Reads camera frames and estimates a stable wrist/hand `4 x 4` pose.
2. Defines and calibrates the camera, tracker, and simulated end-effector
   coordinate frames.
3. Handles confidence, temporary tracking loss, smoothing, and stale data.
4. Publishes a `3 x 4 float64` pose to port `5012`.

If it publishes the existing UDP format, no task or controller changes are
required. A deeper integration could define a generic pose-source interface
and replace `_recv_vive_loop()`, while retaining `_vive_action()`'s relative
calibration logic.

### New glove or hand tracker

For a different glove:

1. Parse the device's joint angles or hand keypoints.
2. Convert them to the 16-value Allegro-compatible order and ranges.
3. Send `float64` targets to `5014`, and to `5016` for a left hand.

If the device produces keypoints, a new GeoRT checkpoint or another
retargeting method can convert them to Allegro targets. If it already produces
robot joint targets, GeoRT can be bypassed.

### New combined teleoperation wrapper

When the new source cannot reasonably publish the current UDP contracts:

1. Add source-specific configuration alongside `SingleArmTeleopConfig` and
   `BimanualTeleopConfig`.
2. Implement a new `gym.ActionWrapper` that outputs the existing 23-value
   single-arm action or right/left 23-value bimanual dictionary.
3. Select the wrapper in each task config, preferably through a reusable
   wrapper factory instead of task-specific branches.
4. Preserve `info["intervene_action"]` and `info["manual_reset"]` so the
   existing recorder continues to work.
5. Test hold behavior, enable-time calibration, malformed/stale inputs,
   action shapes, hand ranges, reset/close cleanup, and recorded replay.

Keeping the raw task action unchanged is the key boundary. It lets new
teleoperation hardware reuse all existing task environments, controllers,
CRAFT mapping, success logic, and demonstration tooling.

## HaMeR vision teleoperation

The DexJoCo HaMeR path is a thin local wrapper around the neighboring
`hand-hamer-vision-teleop` checkout. The wrapper loads the HaMeR/ViTPose
models, reads frames from a camera or video file, and converts the best right
hand detection into two signals:

1. A relative wrist pose built from HaMeR `cam_t` and `global_orient`.
2. CRAFT hand command values from the HaMeR-to-CRAFT calibration bridge.

The action flow is:

```text
video/camera frame
  -> ViTPose right-hand boxes
  -> HaMeR inference
  -> cam_t + global_orient relative to the enable-time frame
  -> 7-value arm target
  -> HamerCraftAdapter
  -> 15-value CRAFT command target
  -> single-arm task Env.step()
  -> CRAFT actuator-range mapping + Panda opspace controller
```

This path is intentionally narrower than the Vive/Rokoko teleop path. It is
currently enabled for single-arm tasks, and only when the task is created with
`hand='craft'` and `teleop_source='hamer'`.

### How to run it

Stable HaMeR teleoperation settings live in
[`configs/teleop/hamer_single_arm.yaml`](../configs/teleop/hamer_single_arm.yaml).
The same wrapper is available for these single-arm tasks:
`water_plant`, `click_mouse`, `fold_glasses`, `hammer_nail`, `pick_bucket`,
and `pinch_tongs`. The collection script only needs the run-specific source
settings:[text](../click_mouse_failure_1_2026-06-10_13-18-57_580766)

```bash
MUJOCO_GL=egl python scripts/record_demos_zarr.py \
  --exp_name water_plant \
  --hand craft \
  --teleop_source hamer \
  --render_mode rgb_array \
  --show_sim_cameras=False \
  --hamer_config configs/teleop/hamer_single_arm.yaml \
  --hamer_camera video \
  --hamer_video_path /home/sadman/Git-Repos/robot-ai/dex_manip/Dex4Lab/third_party/robosuite/data/Arm-Teleop-Me.mp4 \
  --hamer_root /home/sadman/Git-Repos/robot-ai/dex_manip/Dex4Lab/third_party/hand-hamer-vision-teleop \
  --hamer-auto-enable \
  --side-by-side \
  --save-failures
```

The HaMeR path maps camera-space motion into robot/world motion with a live
teleoperation calibration from the YAML config:

```text
position_scale = (1.8, 2.6, 0.03)
axes =
  [[ 0,  0, -1],
   [ 1,  0,  0],
   [ 0, -1,  0]]
workspace_delta_low  = (-0.35, -0.40, -0.35)
workspace_delta_high = ( 0.35,  0.40,  0.35)
```

This deliberately compresses HaMeR depth (`cam_t[2]`) before it reaches the
robot. With the default axis map, robot vertical motion is driven by camera
Y, so tune the second value in `pose_scale` when upward/downward motion feels
too small or too large. Robot left/right motion is driven by camera X, so tune
the first value for horizontal responsiveness. The `workspace_delta_*` values
are relative clamps around the enable-time robot pose; if motion feels like it
hits invisible walls, widen these ranges.

The wrapper also holds the starting wrist orientation by default because
HaMeR's global wrist orientation is camera-frame-relative and can destabilize
the DexJoCo end-effector target. To inspect the mapping during a short run, add
`--hamer_debug_log_interval 10 --hamer_max_frames 60 --max_steps 60`.

For one-off tests without editing the YAML file, repeat `--hamer_override`:

```bash
--hamer_override 'pose_scale=[1.8,2.8,0.03]' \
--hamer_override 'workspace_delta_low=[-0.4,-0.45,-0.35]'
```

With `--side-by-side`, each saved HaMeR episode also writes
`videos/hamer_side_by_side.mp4`, placing the HaMeR joint visualization from the
input stream on the left and the simulation camera on the right. For
`--hamer_camera video`, the collection loop treats one input video as one
teleoperation attempt and stops after that terminal episode instead of resetting
to collect a second demo from the same video.

### Live Logitech webcam teleoperation

For live operation on a monitor, use a visible MuJoCo backend and `human`
rendering. `MUJOCO_GL=egl` is useful for headless/offscreen recording, but it
will not give the operator a live simulation window. On a local desktop, use
`MUJOCO_GL=glfw` or leave `MUJOCO_GL` unset:

```bash
MUJOCO_GL=glfw python scripts/record_demos_zarr.py \
  --exp_name water_plant \
  --hand craft \
  --teleop_source hamer \
  --render_mode human \
  --show_sim_cameras=False \
  --hamer_camera logitech \
  --hamer-device-index 0 \
  --hamer_root /home/sadman/Git-Repos/robot-ai/dex_manip/Dex4Lab/third_party/hand-hamer-vision-teleop \
  --hamer-auto-enable \
  --hamer_visualize_joints \
  --side-by-side \
  --save-failures
```

`--hamer_camera logitech` also accepts the aliases `webcam`, `c920x`, and
`logitech_c920x`. `--hamer-device-index` is the OpenCV camera index, usually
`0` for the first USB webcam. `width`, `height`, and `fps` live in the YAML
config; the camera driver may choose the nearest supported mode and prints the
actual stream size/FPS at startup.

`--hamer_visualize_joints` opens a HaMeR source preview window using the same
joint annotation code from `hand-hamer-vision-teleop`. Press `q` or `Esc` in
that preview to stop the run, or `r` to request a manual reset. If
`--hamer-auto-enable` is omitted, focus the MuJoCo viewer and press `;` to
toggle HaMeR control on after the robot is ready.

For a RealSense color stream, use `--hamer_camera realsense` and set
`realsense_serial` in the YAML, or override it once with
`--hamer_override realsense_serial=<serial>`. The wrapper uses the selected
right hand, so a single visible right hand works best for live teleoperation.
