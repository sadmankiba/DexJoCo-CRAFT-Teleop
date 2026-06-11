# Panda Arm and Allegro Hand Model

DexJoCo models the Panda arm and Allegro hand as one combined MuJoCo model.
The hand is attached directly below the Panda wrist in the MJCF body tree, so
MuJoCo treats the arm and hand as one articulated system.

At runtime, they are controlled differently:

- The Panda receives seven actuator torques computed by an operational-space
  controller from a desired end-effector pose.
- The Allegro hand receives 16 joint-position targets, one for each finger
  joint.

A single-arm policy action therefore has the following layout:

```text
[end-effector position xyz (3), quaternion wxyz (4), Allegro joints (16)]
```

The action has 23 values, but its first seven values are an end-effector pose,
not the seven Panda joint positions.

## Model files

The combined Panda and Allegro MJCF files are under:

```text
dexjoco/dexjoco/sim/envs/xmls/
```

The main variants are:

| File | Purpose |
| --- | --- |
| `panda_allegro_copy.xml` | Standalone single-arm Panda and right Allegro model. |
| `panda_allegro_right.xml` | Namespaced right-side model for bimanual scenes. |
| `panda_allegro_left.xml` | Mirrored and namespaced left-side model for bimanual scenes. |
| `panda_allegro_bimanual.xml` | Small aggregator that includes the right and left models. |

Compiled independently, each single-side model has 23 generalized positions
and 23 actuators: seven for the Panda and 16 for the Allegro hand. The
bimanual include compiles to 46 generalized positions and 46 actuators.

## Single-arm composite: `panda_allegro_copy.xml`

[`panda_allegro_copy.xml`](../dexjoco/dexjoco/sim/envs/xmls/panda_allegro_copy.xml)
is the model included by all current single-arm task arenas.

### Panda arm

The Panda portion contains:

- The pedestal and seven-link Franka Panda body hierarchy.
- Seven hinge joints named `joint1` through `joint7`.
- Visual and collision meshes from `franka_emika_panda/assets/`.
- Seven torque motors named `actuator1` through `actuator7`.
- Joint position, velocity, and torque sensors.
- An `attachment_site` at the wrist, used as the operational-space control
  site and flange observation frame.
- A wrist camera named `handcam_rgb`.

The Panda motor control ranges are torque limits. The first four motors use
`[-87, 87]`, while the final three use `[-12, 12]`.

### Allegro hand

The Allegro palm is a child of the Panda wrist attachment:

```text
Panda link7
  -> attachment
    -> allegro_attachment
      -> allegro_palm
        -> finger bodies and joints
```

The palm's `pos` and `quat` values align the hand with the Panda wrist. Since
the hand is nested in the Panda body tree, no weld constraint is needed.

The hand has four joints per digit:

```text
Index:   ffj0, ffj1, ffj2, ffj3
Middle:  mfj0, mfj1, mfj2, mfj3
Ring:    rfj0, rfj1, rfj2, rfj3
Thumb:   thj0, thj1, thj2, thj3
```

The file defines:

- Visual meshes and simplified collision geoms for the palm and fingers.
- Joint axes, damping, and limits.
- Position actuators named `ffa0` through `ffa3`, `mfa0` through `mfa3`,
  `rfa0` through `rfa3`, and `tha0` through `tha3`.
- Joint-position sensors named like `allegro_right/ffj0_pos`.
- Contact exclusions between the palm and nearby finger-base bodies to avoid
  unwanted self-collision.

The position actuator control ranges match the corresponding joint ranges.
For example, `ffj0` and its `ffa0` actuator both use `[-0.47, 0.47]`.

The file also contains `2f85` default classes that appear to be retained from
an earlier Panda gripper model. They are not used by the active Panda-Allegro
body tree.

## Bimanual variants

[`panda_allegro_right.xml`](../dexjoco/dexjoco/sim/envs/xmls/panda_allegro_right.xml)
contains the same general arm-hand structure, but names are suffixed with
`_right`. Examples include:

```text
joint1_right
actuator1_right
attachment_site_right
ffj0_right
ffa0_right
franka/flange_pos_right
```

The right model is placed at a negative Y offset for the bimanual workspace.
Its Allegro position-actuator default uses `kp=1`, compared with `kp=2` in the
standalone single-arm composite.

[`panda_allegro_left.xml`](../dexjoco/dexjoco/sim/envs/xmls/panda_allegro_left.xml)
uses the corresponding `_left` names and a positive Y offset. It also mirrors
parts of the hand geometry and joint axes, especially the thumb. The ordering
of the left-hand finger joints in Python differs from the right side, so that
ordering must be preserved when interpreting bimanual state and action arrays.

[`panda_allegro_bimanual.xml`](../dexjoco/dexjoco/sim/envs/xmls/panda_allegro_bimanual.xml)
does not define another robot. It simply includes both namespaced models:

```xml
<include file="panda_allegro_right.xml" />
<include file="panda_allegro_left.xml" />
```

The namespacing is necessary because MuJoCo requires unique body, joint,
actuator, sensor, mesh, material, and default-class names after all includes
are expanded.

## How task environments include the model

Each task arena is a top-level MJCF file that combines:

1. A Panda-Allegro model.
2. Task objects.
3. The room, table, cameras, lights, and optional mocap target bodies.
4. Task-specific sensors and assets.

For example,
[`arena_arm_hand_plant.xml`](../dexjoco/dexjoco/sim/envs/xmls/arena_arm_hand_plant.xml)
starts with:

```xml
<include file="panda_allegro_copy.xml" />
<include file="plant.xml" />
<include file="spray.xml" />
```

Other single-arm arenas, including the hammer, bucket, glasses, tongs, and
mouse tasks, also include `panda_allegro_copy.xml`.

Bimanual arenas include `panda_allegro_bimanual.xml` instead. For example,
`arena_arm_hand_bimanual_assembly.xml` combines the two arm-hand models with
the assembly peg and socket.

The Python environment then selects its arena file through `_XML_PATH`. For
example, `PandaWaterPlantGymEnv` loads `arena_arm_hand_plant.xml`.

## How Python controls the combined model

The task environment looks up model elements by their MJCF names. In the
single-arm water-plant environment, it caches:

- Panda joints `joint1` through `joint7`.
- Panda actuators `actuator1` through `actuator7`.
- The operational-space control site `attachment_site`.
- The 16 Allegro joint, actuator, and sensor names.

During reset, the environment writes `_PANDA_HOME` and `_ALLEGRO_HOME` into
MuJoCo `qpos`. It reads the flange sensor pose to initialize the end-effector
target.

During each simulation step:

1. The first seven action values provide the desired flange pose.
2. The operational-space controller computes Panda joint torques.
3. The torques are written to the seven Panda motor controls.
4. The final 16 action values are written to the Allegro position actuators.
5. MuJoCo advances the physics simulation.

In simplified form:

```python
tau = opspace(..., pos=target_position, ori=target_quaternion)
data.ctrl[panda_actuator_ids] = tau
data.ctrl[allegro_actuator_ids] = allegro_joint_targets
mujoco.mj_step(model, data)
```

The policy wrappers preserve this convention:

- Single arm: one 23-value action.
- Bimanual: a 46-value policy action, converted into right and left 23-value
  actions.

Teleoperation also assumes 16 hand values per side.

## Introducing another simulation hand

The amount of work depends on whether the new hand can preserve the current
16-value Allegro-shaped interface.

### Minimal-change compatibility path

The smallest integration keeps the existing 16 hand action slots and the
existing joint, actuator, and sensor names. The new MJCF can internally map
those controls to a different-looking or mechanically different hand.

Steps:

1. Create a combined model such as `panda_newhand.xml`.
   - Keep the Panda portion, `attachment_site`, flange sensors, and wrist
     camera.
   - Replace the `allegro_palm` subtree with the new hand.
   - Attach the new palm below the Panda wrist attachment.
   - Add visual meshes, collision geoms, inertials, joint limits, actuators,
     sensors, and required self-collision exclusions.

2. Preserve the current external hand interface where practical.
   - Expose 16 position actuators in the existing order.
   - Preserve names such as `ffj0`, `ffa0`, and
     `allegro_right/ffj0_pos`, or add an MJCF/Python mapping that presents
     equivalent names.
   - Define a compatible home pose.

3. Create a task arena variant that includes `panda_newhand.xml` instead of
   `panda_allegro_copy.xml`.

4. Point a task environment's `_XML_PATH` to the new arena and update its hand
   home pose if needed.

5. Validate reset, zero-action holding, full joint-range sweeps, contacts,
   grasping, and offscreen rendering.

Keeping the current names and 16-value ordering allows the existing policy
wrappers, teleoperation wrappers, observation layout, datasets, and OpenPI
configuration to remain mostly unchanged.

### Different-DOF hand

A hand with a different number of independently controlled joints requires
more than an XML replacement because the current code assumes Allegro's 16
joints in several places.

In addition to the MJCF work above, update:

1. **Task environment classes**
   - Replace `_N_ALLEGRO`, `_ALLEGRO_HOME`, joint names, actuator names, and
     sensor names.
   - Update action parsing, reset behavior, observation construction, and any
     task logic that depends on a particular finger.

2. **Policy wrappers**
   - Change action dimensions and right/left action slicing in
     `dexjoco/tasks/policy_wrappers.py`.

3. **Teleoperation wrappers**
   - Change the expected hand-vector sizes and mappings in
     `dexjoco/tasks/sim_teleop.py`.

4. **OpenPI client and policy transforms**
   - Update single-arm and dual-arm state/action sizes and action conversion.
   - Retrain or adapt policies because existing checkpoints predict 16 Allegro
     joint targets per hand.

5. **Datasets and demonstrations**
   - Record or convert demonstrations with the new state and action layout.
   - Recompute normalization statistics.

6. **Bimanual MJCF**
   - Add uniquely named right and left variants, then include both through a
     small bimanual aggregator.

7. **Tests and tools**
   - Update manual control, headless environment tests, replay tools, and any
     scripts that assume action sizes of 23 or 46.

Single-arm physical-hand selection is centralized in `hand_models.py`.
Bimanual integration would still need side-specific names, composition, and
ordering.

## CRAFT integration in single-arm tasks

All single-arm environments support `hand="allegro"` and `hand="craft"`:
`water_plant`, `fold_glasses`, `click_mouse`, `hammer_nail`, `pinch_tongs`,
and `pick_bucket`. CRAFT integration follows the compatibility path above:

- `hand_models.py` loads the selected task arena with `MjSpec`, removes
  the Allegro fingers, actuators, sensors, and exclusions, then attaches the
  finger mechanism from `CRAFT-hand-MJCF/craft_hand_robosuite.xml` at
  `attachment_site`.
- CRAFT meshes and MJCF remain in the sibling `CRAFT-hand-MJCF` repository;
  DexJoCo does not copy them or maintain a duplicate Panda-CRAFT XML.
- The compiled CRAFT scene retains the five equality constraints that couple
  each medial and distal finger joint.
- The environment keeps the 23-value single-arm policy action and 16-value
  hand observation, so existing wrappers and policy-facing code do not need a
  different action shape.
- `SingleArmHand` centralizes physical joint and actuator IDs, reset/default
  poses, action mapping and clipping, and Allegro-compatible observations.
  Each task uses this adapter instead of duplicating Allegro-specific control.

The policy-facing values always use Allegro control ranges. Before mapping,
each Allegro target is normalized to a percentage of its own control range.
Those percentages map to CRAFT's 15 actuators as follows:

```text
normalized Allegro digit [sideways, forward, medial, distal]
    -> normalized CRAFT digit [sideways, forward, medial]

Allegro ring -> CRAFT ring and CRAFT pinky
```

The mapped percentages are then denormalized into CRAFT's physical actuator
ranges, with deliberate compatibility exceptions. CRAFT permits substantially
wider non-thumb abduction/adduction than Allegro, so the mapping uses one
tenth of the XML sideways range for index, middle, ring, and pinky:

```text
CRAFT XML sideways range:      [-1.5710, 1.5710]
CRAFT compatibility range:     [-0.1571, 0.1571]
```

For non-thumb coupled medial-distal actuators, the mapping uses the Allegro
medial percentage and ignores Allegro distal to avoid over-curling. These
non-thumb coupled controls use 75% of the physical CRAFT XML range. The CRAFT
thumb keeps broad physical ranges in the compatibility mapping, except
`craft_thumb_mcp` starts at Allegro `thj0`'s lower value instead of CRAFT's
fully tucked lower stop:

```text
CRAFT thumb_mcp XML range:           [-1.5710, 1.5710]
CRAFT thumb_mcp compatibility range: [ 0.2630, 1.5710]
CRAFT thumb_2 compatibility range:   [-0.3920, 2.0000]
CRAFT thumb_3 compatibility range:   [ 0.0000, 1.9200]
```

The CRAFT XML limits remain unchanged. CRAFT state is converted back
similarly: clip non-thumb sideways values to the compatibility range,
normalize CRAFT values, duplicate each coupled percentage into Allegro medial
and distal slots, average CRAFT ring/pinky percentages for the Allegro ring
slots, and denormalize into Allegro ranges. Other values outside a source
range are also clipped. The fixed physical range constants in
`hand_models.py` are checked against both source XMLs by
`tests/test_hand_models.py`.

### Thumb control ordering

The original CRAFT thumb axes do not correspond cleanly to Allegro:
`thumb_mcp` is nearly parallel to Allegro `thj1`, while neither original
CRAFT joint accurately reproduces Allegro `thj0`. Merely swapping the two
controls therefore improves one axis but does not make the thumb chains
kinematically equivalent.

DexJoCo instead keeps the intuitive ordering:

```text
Allegro thj0 -> CRAFT thumb_mcp
Allegro thj1 -> CRAFT thumb_2
```

and modifies the composed CRAFT model through reusable helpers in
`hand_models.py`:

- `configure_allegro_compatible_craft_thumb()` updates the first two CRAFT
  thumb hinge axes and the second hinge pivot.
- `align_craft_spec_to_allegro()` applies the complete mount, digit, and thumb
  alignment to any standalone CRAFT `MjSpec`; it is not tied to
  `water_plant`.
- The CRAFT thumb compatibility range keeps broad CRAFT limits while raising
  the `thumb_mcp` lower bound to Allegro `thj0`'s lower/home-adjacent value so
  reset does not drive the thumb to CRAFT's fully tucked physical stop.
- The CRAFT home pose is derived from `ALLEGRO_HOME` rather than resetting all
  CRAFT joints to zero.

Tests verify the configured first-two CRAFT thumb axes, the adjusted second
thumb pivot, the mapping order, and the configured compatibility ranges. The
original `craft_hand_robosuite.xml` remains unchanged.

This does not make every CRAFT thumb mesh point follow the Allegro thumb
exactly. The hands have different link shapes, link lengths, distal joints,
and fingertip locations. The override matches the policy-relevant first-two
joint-chain kinematics while retaining CRAFT geometry and a physically local
first thumb pivot.

### Allegro-aligned hybrid mount

The standalone CRAFT base is long and its original mount orientation points
the fingers in a different direction from DexJoCo's Allegro hand. Attaching
that model without adjustment changes the hand workspace substantially.

The composed model therefore uses an Allegro-palm / CRAFT-finger hybrid:

- The original Allegro wrist attachment and palm visual/collision geometry
  remain in exactly the same pose.
- The long CRAFT base mesh and unused CRAFT end-effector visualization sites
  are omitted.
- A solved rigid mount transform aligns CRAFT's finger-length and
  finger-spread axes with the neutral Allegro hand.
- The four non-thumb fingers retain CRAFT's original close spacing of about
  `21 mm` between neighboring roots. A shared offset keeps the group centered
  on the fitted hybrid mount, while per-finger depth offsets preserve the
  natural finger-length profile. This reduces the index-to-pinky root span
  from about `148 mm` in the earlier Allegro-matched layout to about `63 mm`.
- The CRAFT thumb receives an additional rigid transform to align its neutral
  link centers with the Allegro thumb.
- Contact exclusions between the retained Allegro palm and CRAFT moving links
  prevent the hybrid interface from blocking finger motion.

The mount transform was initially fitted from corresponding neutral-pose mesh
centers. The non-thumb fingers are intentionally closer than their Allegro
counterparts because CRAFT fingers are thinner and benefit from a denser
grasping surface. Exact mesh overlap is impossible because the two hands have
different link lengths, finger widths, and thumb construction.

The resulting mount preserves the original Allegro palm footprint and places
CRAFT's task-relevant finger workspace close to the Allegro workspace. This
is more suitable for evaluating Allegro-trained policies through the
Allegro-to-CRAFT action mapping than attaching the unmodified CRAFT base.

The same composition and `SingleArmHand` adapter are used by every single-arm
task. Bimanual support still requires side-specific naming and mappings.

### CRAFT Mount Constants

In MuJoCo, these values are **local-frame transforms**, not world-frame constants.

For `pos` and `quat`:

```python
body.pos   # translation of child frame origin in parent frame
body.quat  # rotation of child frame relative to parent frame, MuJoCo order = w x y z
```

To convert a MuJoCo quaternion to local X/Y/Z axes:

```python
from scipy.spatial.transform import Rotation as R
import numpy as np

q_wxyz = np.array([w, x, y, z])
rot = R.from_quat([x, y, z, w])
R_parent_child = rot.as_matrix()

x_axis_in_parent = R_parent_child[:, 0]
y_axis_in_parent = R_parent_child[:, 1]
z_axis_in_parent = R_parent_child[:, 2]
```

The columns of the matrix are the child frame’s local `+X`, `+Y`, `+Z` directions expressed in the parent frame.

**CRAFT_MOUNT_POS / CRAFT_MOUNT_QUAT**

These place the CRAFT `base` body relative to DexJoCo’s `attachment_site`.

```python
CRAFT_MOUNT_POS = (-0.0132, -0.0119, -0.0511)
CRAFT_MOUNT_QUAT = (0.5020, -0.4985, -0.4980, 0.5015)
```

Approximate local axes of CRAFT base in the attachment-site frame:

```text
CRAFT local +X -> [ 0.001,  1.000,  0.000]
CRAFT local +Y -> [-0.007,  0.000, -1.000]
CRAFT local +Z -> [-1.000,  0.001,  0.007]
```

So the CRAFT base is mostly rotated such that:
- CRAFT `+X` points along attachment `+Y`
- CRAFT `+Y` points along attachment `-Z`
- CRAFT `+Z` points along attachment `-X`

**CRAFT_DIGIT_OFFSETS**
These are local body positions inside the CRAFT model, mostly relative to the CRAFT palm/base hierarchy:

```python
"index1":  (0.0141, 0.0, -0.0026)
"middle1": (0.0141, 0.0,  0.0050)
"ring1":   (0.0141, 0.0, -0.0025)
"pinky1":  (0.0141, 0.0, -0.0099)
"thumbmcp":(-0.0338, 0.0144, -0.0276)
```

The non-thumb fingers are shifted to preserve CRAFT’s close spacing while aligning the group to Allegro. These are not world positions. They are local offsets applied before the CRAFT model is attached to the robot.

**CRAFT_DIGIT_QUATS**
Currently only thumb MCP is overridden:

```python
"thumbmcp": (0.851774, -0.300750, 0.428040, 0.028494)
```

Approximate local axes of `thumbmcp` in its parent frame:

```text
thumbmcp local +X -> [ 0.632, -0.209, -0.746]
thumbmcp local +Y -> [-0.306,  0.818, -0.488]
thumbmcp local +Z -> [ 0.712,  0.537,  0.453]
```

After combining with `CRAFT_MOUNT_QUAT`, approximate thumb MCP axes in the attachment-site frame are:

```text
thumbmcp local +X -> [ 0.748,  0.631,  0.204]
thumbmcp local +Y -> [ 0.482, -0.306, -0.821]
thumbmcp local +Z -> [-0.456,  0.713, -0.534]
```

**CRAFT_ALLEGRO_THUMB_JOINTS**
These override thumb joint axes and one pivot position:

```python
"thumb_mcp": {
    "axis": (-0.6905, -0.5068, 0.5161),
},
"thumb_2": {
    "axis": (-0.3184, -0.4277, -0.8460),
    "pos": (-0.0221, -0.1265, -0.0481),
},
```

Important: MuJoCo `joint.axis` is expressed in the **local body frame of that joint/body**, not directly in world frame.

So `thumb_mcp.axis = (-0.6905, -0.5068, 0.5161)` means the hinge rotates around that vector in the `thumbmcp` body frame. To see it in the parent/attachment frame, multiply by the body rotation matrix.

Approximate transformed axes:

```text
thumb_mcp axis in thumbmcp parent frame -> [ 0.086,  0.007,  0.996]
thumb_mcp axis in attachment-site frame -> [-0.996,  0.087,  0.000]

thumb_2 axis in thumbmcp parent frame   -> [-0.673, -0.737,  0.063]
thumb_2 axis in attachment-site frame   -> [-0.059, -0.673,  0.738]
```

So the thumb overrides are trying to make the first two CRAFT thumb hinge axes behave like Allegro’s corresponding thumb joints after all the body rotations are applied.
