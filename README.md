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
- `tasks/nanophysx_pinch_lift/pinch_lift_scene.py` wraps that model for nanophysx.
- `tasks/nanophysx_pinch_lift/pinch_lift_env.py` owns actions, observations, rewards, resets, and termination.
- `tasks/nanophysx_pinch_lift/train.py` and `tasks/nanophysx_pinch_lift/visualize.py` train and replay the policy.

The dependency direction is:

```text
training -> RL environment -> backend scene wrapper -> shared MJCF
                                             `-> nanosim/_nanosim -> nanophysx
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

`tasks/pinch_lift_models/pinch_lift.xml` composes the shared mechanical scene. The scene
wrapper loads it through the deliberately task-scoped translator in `src/nanosim/mjcf.py`, then adds
solver and contact settings before constructing the native backend objects. The
physics engine remains independent of XML parsing and hidden task tuning.

## Install and verify the engine

```sh
uv sync --frozen
uv run --frozen python -c "import nanosim; print(nanosim.Simulation)"
```

The checked-in `uv.lock` reproduces the Python 3.11 core, task, and development environment.

The wheel contains the public `nanosim` package and its private native extension. It does not contain
the pinch-and-lift scene, environment, configuration, or task dependencies. The native CMake target
also builds without referring to `tasks`.

Verify the source-tree example with:

```sh
uv run --frozen python tasks/nanophysx_pinch_lift/test.py
```

The existing evaluation loads the hand and cube from the shared MJCF model and runs the parallel,
cube-push, and pinch-and-lift checks with both PGS and TGS.

## Train and visualize

```sh
uv run --frozen python tasks/nanophysx_pinch_lift/train.py
uv run --frozen python tasks/nanophysx_pinch_lift/visualize.py
```

Set `training.ppo_updates` in `tasks/nanophysx_pinch_lift/rl_config.yaml` to choose the number of PPO
updates. The trainer derives the total transition count as
`ppo_updates * num_envs * rollout_steps`.

These commands use the single locked development dependency group. MJCF, Python scene,
environment, and configuration changes do not require rebuilding the extension. Changes to C++
physics or bindings do.
