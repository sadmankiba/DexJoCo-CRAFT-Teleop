# Arm and Hand Control

At line 351 of `eval_dexjoco_openpi.py`, `env` is a `DexJoCoOpenPIEnv`, so the first `step()` called is:

[dexjoco_openpi_env.py:106](../dexjoco/dexjoco_openpi_client/dexjoco_openpi_env.py)

```python
def step(self, action):
    env_action = self._process_action(action)
    obs, reward, terminated, truncated, info = self.env.step(env_action)
```

For `water_plant`, the complete call path is:

```text
eval_dexjoco_openpi.py
  env.step(action)
    |
    v
DexJoCoOpenPIEnv.step()
    |
    v
DexjocoObsAdapter.step()          # inherited Gymnasium ObservationWrapper
    |
    v
SingleArmPolicyWrapper.step()     # inherited Gymnasium ActionWrapper
    |
    v
PandaWaterPlantGymEnv.step()      # actual arm and hand control
```

The underlying environment is assembled in [water_plant/config.py:25](../dexjoco/dexjoco/dexjoco/tasks/water_plant/config.py):

```python
env = PandaWaterPlantGymEnv(...)
env = SingleArmPolicyWrapper(env)
env = DexjocoObsAdapter(env, ...)
```

**Action conversion**

OpenPI returns a 22-dimensional action:

```text
[position xyz: 3, rotation vector: 3, Allegro joints: 16]
```

`DexJoCoOpenPIEnv._process_action()` converts the rotation vector into a quaternion, producing a 23-dimensional action:

```text
[position xyz: 3, quaternion wxyz: 4, Allegro joints: 16]
```

See [dexjoco_openpi_env.py:204](../dexjoco/dexjoco_openpi_client/dexjoco_openpi_env.py).

**Actual arm and hand control**

The real control happens in [panda_water_plant_env.py:475](/home/sadman/Git-Repos/robot-ai/dex_manip/Dex4Lab/third_party/dexjoco/dexjoco/dexjoco/sim/envs/panda_water_plant_env.py:475):

```python
xyz = action[:3]
wxyz_quat = action[3:7]
allegro_angles = action[7:23]
```

Arm control:

```python
self._data.mocap_pos[0] = xyz
self._data.mocap_quat[0] = wxyz_quat

tau = opspace(...)
self._data.ctrl[self._panda_ctrl_ids] = tau
```

The target end-effector pose is passed through the operational-space controller in [opspace.py:59](/home/sadman/Git-Repos/robot-ai/dex_manip/Dex4Lab/third_party/dexjoco/dexjoco/dexjoco/sim/controllers/opspace.py:59), producing Panda joint torques.

Hand control:

```python
self._data.ctrl[self._allegro_ctrl_ids] = allegro_angles
```

Thus, the arm uses operational-space torque control, while the 16 hand values are written directly as Allegro actuator controls. Each environment task defines its own final `step()` implementation in its corresponding file under `dexjoco/sim/envs/`.