# nanoSim

nanoSim is a compact educational robotics physics engine. Its numerical core implements
articulation dynamics, convex collision detection, persistent contacts, and PGS and TGS constraint
solvers. The current engine scope is deliberately fixed to one articulation, one dynamic rigid
body, and one ground plane.

The pinch-and-lift task is a downstream example, not part of the physics engine:

- `src/nanophysx/` contains the generic physics implementation.
- `src/nanophysx/numerical_constants.h` contains only fixed numerical tolerances and iteration limits
  used by the algorithms.
- `src/nanophysx/simulation_settings.h` and `src/nanophysx/contact_material.h` define caller-configurable
  physics data.
- `src/nanophysx/simulation.h` owns the fixed-scope runtime and delegates to the existing physics
  routines.
- `src/controllers/` contains reusable controllers that are outside the core physics target.
- `src/nanosim` is the public Python API source package.
- `src/nanosim/mjcf.py` translates the fixed pinch-and-lift MJCF subset into nanophysx.
- `src/bindings/nanophysx_bindings.cpp` implements its private native `_nanosim` module.
- `tasks/pinch_lift_models/` contains the shared hand, cube, ground, actuator, and collision model.
- `tasks/nanophysx_pinch_lift/pinch_lift_env.py` builds the simulation and owns actions, observations,
  rewards, resets, and termination.
- `tasks/nanophysx_pinch_lift/train.py` and `tasks/nanophysx_pinch_lift/visualize.py` train and replay the policy.

The dependency direction is:

```text
training -> RL environment -> shared MJCF + nanosim/_nanosim -> nanophysx
```

The root build and `nanosim` wheel have no dependency on the pinch-and-lift task or RL code.

## Python API

The API uses plain construction functions and concrete physics objects. Arrays passed to the C++
extension are contiguous NumPy `float32` arrays. Solver, manifold, and material fields use the same
nested groups as their C++ structs. Configure them before constructing `Simulation`, which copies
the supplied settings, articulation, and rigid body.

```python
import nanosim as ns
import numpy as np

settings = ns.SimulationSettings()
settings.physics_dt = 0.002
settings.gravity = np.array([0.0, 0.0, -9.81], dtype=np.float32)
settings.rigid_body_momentum_damping_rate = 0.1
settings.solver_type = ns.SolverType.TGS
settings.tgs.position_iterations = 24
settings.tgs.velocity_iterations = 1
settings.ground_normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
settings.ground_offset = 0.0
settings.ground_material.static_friction = 0.6
settings.ground_material.dynamic_friction = 0.45
settings.ground_material.restitution = 0.3

articulation = ns.Articulation()
articulation.cfm_scale = 0.025
joint = ns.make_revolute_joint(
    np.array([0.0, 1.0, 0.0], dtype=np.float32),
    np.zeros(3, dtype=np.float32),
    np.array([0.0, 0.0, -0.05], dtype=np.float32),
)
joint.limit_lower = -0.5
joint.limit_upper = 0.5
joint.limits_enabled = True
link = ns.make_capsule_body_properties(0.1, 0.045, 0.005)
link.contact_offset = 0.00025
link.rest_offset = 0.0
link.material.static_friction = 0.6
link.material.dynamic_friction = 0.45
link.material.restitution = 0.3
link.max_contact_impulse = 5.0
articulation.add_link(-1, link, joint)
articulation.set_base_pose(
    np.array([0.0, 0.0, 0.1], dtype=np.float32),
    np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
)

body_properties = ns.make_box_body_properties(
    0.05, np.array([0.0125, 0.0125, 0.0125], dtype=np.float32)
)
body_properties.contact_offset = 0.00025
body_properties.rest_offset = 0.0
body_properties.material.static_friction = 0.6
body_properties.material.dynamic_friction = 0.45
body_properties.material.restitution = 0.3
body_properties.max_contact_impulse = 5.0
body = ns.RigidBody(body_properties)
body.set_state(
    np.array([0.0, 0.0, 0.0125], dtype=np.float32),
    np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    np.zeros(3, dtype=np.float32),
    np.zeros(3, dtype=np.float32),
)

simulation = ns.Simulation(articulation, body, settings)
simulation.step()
```

`tasks/pinch_lift_models/pinch_lift.xml` composes the shared mechanical scene. The task
loads it through the deliberately task-scoped translator in `src/nanosim/mjcf.py`, then adds
solver and contact settings before constructing the native backend objects. The
physics engine remains independent of XML parsing and hidden task tuning.

The six-axis readout is `sim.link_incoming_joint_force(link_id)`, or
`nanophysx::linkIncomingJointForce(sim, linkId)` in C++. It returns
`[Fx, Fy, Fz, Tx, Ty, Tz]` in N and Nm: the parent-on-child wrench at the incoming
joint origin, expressed in child axes. It includes gravity, inertia, and contact
loads, including sliding and torsional friction. Both PGS and TGS support the
readout; torsional friction itself remains TGS-only. Values describe the latest
physics step and are zero after reset.

`environment.model.fixed_joint_sensor_bodies` selects rigid sensor attachments.
The task enables `index_distal` and `thumb_distal`, retaining each entire capsule's
mass and collider downstream of its fixed attachment at the distal joint origin.
The eight actions and policy observations are unchanged. For an existing task
environment, read the index fingertip with
`env.sim.link_incoming_joint_force(env.contact_sensor_link_ids[0])`.
Saved run configurations created before this field need it added under
`environment.model`: use `[]` to retain their original topology, or
`[index_distal, thumb_distal]` to enable the attachments.

## Install and verify the engine

```sh
uv sync --frozen
uv run --frozen python -c "import nanosim; print(nanosim.Simulation)"
```

The checked-in `uv.lock` reproduces the Python 3.11 core, task, and development environment.

The wheel contains the public `nanosim` package and its private native extension. It does not contain
the pinch-and-lift scene, environment, configuration, or task dependencies. The native CMake target
also builds without referring to `tasks`.

## Train and visualize

The task is to pinch the cube between the index finger and thumb, lift its center at least
5 mm above its reset height with no upper height limit, and hold that lift with both fingertips
contacting for 2.5 seconds, as measured at consecutive control steps. Total orientation error,
including twist, must stay below 1 degree at each control step; a violation fails the episode. Losing lift
or either contact resets the hold timer. Horizontal displacement from reset receives only a
reward penalty, active from the first lift. Completing the continuous hold succeeds.
In `tasks/nanophysx_pinch_lift/rl_config.yaml`, `observation` defines normalization and `action`
defines decimation and residual scaling. `termination` groups success, failure, and timeout
settings; termination and truncation remain distinct outputs. `reward` defines reward weights,
the horizontal penalty activation height, and the contact-force reward scale. Joint ranges
come from the shared XML, with task-specific overrides under `environment.model.joints`.
Checkpoint replay uses the `rl_config.yaml` saved beside the selected checkpoint, including
its task criteria, physics settings, and seed.

```sh
uv run --frozen python tasks/nanophysx_pinch_lift/train.py
uv run --frozen python tasks/nanophysx_pinch_lift/visualize.py
uv run --frozen python tasks/nanophysx_pinch_lift/visualize.py --checkpoint runs/RUN/checkpoint.pt
```

Without options, replay loads the most recently modified checkpoint under `runs/`, using its
training seed and deterministic actions. The replay options are `--speed` and `--checkpoint`.

The replay uses PyVista/VTK for smooth meshes, lit materials, and ground shadows. Drag to orbit,
shift-drag to pan, and scroll to zoom. Use `--speed 1` for real-time playback. Appearance settings
are in the `visualization` section of `tasks/nanophysx_pinch_lift/rl_config.yaml`;
geometry and motion come from the simulator.
The scene opens in one window. A final summary prints once per rollout before playback:
lift, horizontal displacement, total orientation error, fingertip contacts, peak measurements,
continuous hold duration, the XY penalty state, and success or failure. Task criteria and peaks
are checked after each complete decimation block, independently of the shaped reward.
Each policy action holds its joint targets for `action.decimation` physics steps.
The control timestep is `physics_dt * decimation`: 0.02 s (50 Hz) with the default settings.
Replay keeps its data in memory and writes no logs or reports.

Training runs PPO without separate evaluation episodes and saves one checkpoint after all
updates complete. All training settings come from the task's `rl_config.yaml`; `train.py`
has no command-line options. Each run starts fresh; `training.run_name` optionally names its
output directory. Run `visualize.py` afterward to check the saved deterministic
policy, view its rollout, and print the final task metrics.

`policy.py` owns the agent, rollout buffers, timeout bootstrapping, advantages, and PPO updates.
`train.py` handles configuration, environment setup, logging, and checkpoints.
`visualize.py` loads saved policies and replays them with their metrics.
`pinch_lift_env.py` defines the MDP and its quaternion helpers; training and replay load their
YAML configuration directly.

Each training run creates one directory under `runs/` containing only:

- `checkpoint.pt`: the final model weights, saved once when training completes.
- `events.out.tfevents.*`: one TensorBoard file with training metrics only.
- `rl_config.yaml`: the effective configuration used for the run.

View training metrics in TensorBoard:

```sh
uv run --frozen tensorboard --logdir runs --samples_per_plugin=scalars=10000
```

Open `http://localhost:6006`. Training charts use collected transitions as Step.

Set `training.ppo_updates` in `tasks/nanophysx_pinch_lift/rl_config.yaml` to choose the number of PPO
updates. The trainer derives the total transition count as
`ppo_updates * num_envs * rollout_steps`.

These commands use the single locked development dependency group. MJCF, Python scene,
environment, and configuration changes do not require rebuilding the extension. Changes to C++
physics or bindings do.
