# nanophysx

Inspired by Karpathy and with the help of generous codex resets, we built nanophysx. At the risk of tokenmaxxing, byte-for-byte reproduction of physics engine isn't optimized and is not the goal here. I try to reduce parity to the best possible extent, at least for the most critical parts of the physics simulation pipeline. The pedantic reader might find it useful to burn tokens and seek the finer details.

The C++ physics engine provides a Python API that you can access with `import sim`. It implements reduced-coordinate articulation dynamics (ABA), convex collision detection, persistent contacts, and Projected Gauss-Seidel (PGS) and Temporal Gauss-Seidel (TGS) constraint solvers.

The engine supports one articulation tree, one free rigid body, and one ground plane.
Articulations use revolute joints and locked joints for fixed attachments. Physical geometry
uses boxes and capsules. The implementation uses C++17 and Eigen, with pybind11 providing
the Python interface.

The source follows the simulation pipeline.

| Path | Responsibility |
| --- | --- |
| `src/nanophysx/types.h` | Model, settings, state, scratch storage, and the `Simulation` declaration. |
| `src/nanophysx/spatial_math.h` | Spatial vectors, transforms, and quaternion operations. |
| `src/nanophysx/state.h` | State access, active joint arrays, and rigid-body velocity updates. |
| `src/nanophysx/setup.h` | Inertia, articulation topology, collision pairs, construction, and reset. |
| `src/nanophysx/dynamics.h` | Kinematics, articulated-body dynamics, impulse responses, and joint forces. |
| `src/nanophysx/collision.h` | GJK/EPA witnesses, feature clipping, and contact generation. |
| `src/nanophysx/manifold.h` | Persistent contacts, friction patches, contact reduction, and impulse caching. |
| `src/nanophysx/constraints.h` | Joint drive, friction, and limit constraint preparation. |
| `src/nanophysx/contact.h` | Contact material combination and normal, sliding, and torsional constraints. |
| `src/nanophysx/solver.h` | PGS/TGS iterations, integration, and the simulation step. |
| `src/nanophysx/sensor.h` | Joint wrenches, contact force histories, and penetration measurements. |
| `src/sim/` | Python package, MJCF/configuration helpers, and `nanophysx_bindings.cpp`. |
| `tasks/pinch_lift_models/` | Shared hand, cube, ground, actuator, and collision scene. |
| `tasks/nanophysx_pinch_lift/` | Gymnasium environment, PPO training, evaluation, and replay. |

A physics step computes articulation and rigid-body velocities, generates contacts, prepares
joint and contact constraints, and runs the selected solver. PGS integrates poses using the
velocities saved after its position phase. TGS advances temporary poses during its position
iterations. The step clears applied forces and checks that the resulting state is finite.

Both solvers support `k_matrix` and `impulse_response_basis` contact responses. Joint constraints
follow a precomputed depth-first traversal of the articulation. With external contacts, each
iteration solves joint drives, friction, and position limits, then external contacts, then
per-link ground contacts and velocity limits. Without external contacts, the ground contacts
and velocity limits are processed during the joint traversal. TGS drives are solved during
the position iterations.

Both PGS and TGS support sliding friction and single-anchor torsional friction. Torsional
patch radii configure the twist resistance. The PGS torsional row extends PhysX's PGS
feature set.

## Install and verify the engine

Use Python 3.11 or later, CMake 3.20 or later, a C++17 compiler, and Eigen3. Run the commands
from the repository root.

```sh
uv sync --frozen
uv run --frozen python -c "import sim; print(sim.Simulation)"
```

The distribution and Python package are named `sim`. Its private native extension is
`sim._sim`. The build configuration is in `CMakeLists.txt` and `pyproject.toml`, and
`uv.lock` pins the Python dependencies.

After changing C++ physics or bindings, rebuild the extension.

```sh
uv sync --frozen --reinstall-package sim
```

## Python API

Construct `sim.Simulation(values)` with a dictionary containing `model`, `solver_settings`,
`collision`, and `initial_state`. The model describes bodies, joints, materials, gravity,
base pose, and ground. Solver and collision settings select the algorithms, iteration counts,
contact tolerances, and numerical safeguards.

Arrays passed to the extension are contiguous NumPy `float32` arrays. Coordinates are
right-handed with z up. Physical quantities use meters, kilograms, seconds, and radians.
Quaternion arrays use `[w, x, y, z]`.

The included scene and configuration provide a complete example of constructing and stepping
the engine.

```python
from pathlib import Path

import yaml

import sim
from sim.mjcf import load_mjcf
from sim.model import parse_simulation

config = yaml.safe_load(Path("tasks/nanophysx_pinch_lift/rl_config.yaml").read_text())
scene = load_mjcf(Path("tasks/pinch_lift_models/pinch_lift.xml"))
values, physical_link_ids, joint_names = parse_simulation(scene, config["environment"])

simulation = sim.Simulation(values)
simulation.set_joint_position_targets(simulation.joint_positions)
status = simulation.step()
assert status == sim.StepStatus.OK

print(simulation.joint_positions)
print(simulation.rigid_body_position)
```

`sim.mjcf` translates the MJCF elements used by the included hand, cube, and ground scene.
`sim.model` combines the scene topology with configured physical properties and initial state.
The simulation exposes active joint positions, velocities, limits, rigid-body state, and link poses.
Joint position targets are write-only through `simulation.set_joint_position_targets(...)`.
`simulation.reset(values["initial_state"])` restores the initial state.

Read a joint wrench with `simulation.link_incoming_joint_force(link_id)`. The result is
`[Fx, Fy, Fz, Tx, Ty, Tz]` in newtons and newton-meters at the incoming joint origin,
expressed in child axes. It includes gravity, inertia, and contact loads. Readings describe
the latest physics step and are zero after reset.

`simulation.step_with_contact_sensors(...)` advances several physics steps and fills
caller-provided force and wrench history buffers. Contact normal forces and six-axis joint
wrenches are sampled in world axes. The return value contains the step status, history index,
and maximum fingertip penetration over the physics steps.

## Pinch-and-lift example

The example uses the index finger and thumb to lift a cube. Its environment has eight actions
and 55 observations, including twelve fingertip wrench components. Fixed sensor attachments
are selected with `environment.model.fixed_joint_sensor_bodies`. The task uses
`index_distal` and `thumb_distal` and averages the last
`observation.sensor_history_steps` physics samples.

The task configuration is `tasks/nanophysx_pinch_lift/rl_config.yaml`. It contains observation
scales, action decimation, episode criteria, reward weights, physical properties, and training
settings. Joint connections and ranges come from the shared MJCF scene.

Success is checked at the final RL step. Both fingertips must contact the cube, its center
must be above its reset height, horizontal drift must be at most 5 mm, and rotation error
must stay below 3 degrees. Episodes end on a rotation or drift violation, a fall, numerical
failure, or the 500-step endpoint. A fall is recorded when the cube descends after being
lifted with both fingertips and losing either contact. All endings are terminal for PPO.
The hold timer starts at 5 mm with both contacts and reports continuous-hold diagnostics.

The ongoing reward is `10 × |lift_mm| − 5 × |drift_mm| − 5 × |rotation_deg|`.
Lift is rewarded while both fingertips contact the cube. Drift and rotation costs apply
regardless of contact. Successful final steps also receive `100 + 20 × lift_mm`.
Failed ending steps receive `−100`. Rewards are applied once per RL step.

Each policy action holds its joint targets for `action.decimation` physics steps. The default
control timestep is `0.002 × 10 = 0.02` seconds. The default training configuration uses seed 3,
40 environments, three workers, and 200 PPO updates per policy. Transitions per policy are
`ppo_updates × num_envs × rollout_steps`.

```sh
uv run --frozen python tasks/nanophysx_pinch_lift/train.py
uv run --frozen python tasks/nanophysx_pinch_lift/train.py --single
uv run --frozen python tasks/nanophysx_pinch_lift/train.py --torsion-on-off
uv run --frozen python tasks/nanophysx_pinch_lift/visualize.py
uv run --frozen python tasks/nanophysx_pinch_lift/visualize.py --checkpoint runs/RUN/checkpoint.pt
uv run --frozen python tasks/nanophysx_pinch_lift/evaluate.py runs/RUN/checkpoint.pt
```

By default, `train.py` trains and evaluates four policies sequentially, pairing PGS and TGS
with both contact response modes. The default configuration enables fingertip torsion.
`--torsion-on-off` repeats the four runs with torsion disabled, for eight runs total.
`--single` trains only the configured solver and contact mode. Each run starts from a fresh
policy. Use `--config PATH` to select a configuration and `--name` to override `training.run_name`.

Replay uses deterministic actions and the seed and configuration saved beside the checkpoint.
Without `--checkpoint`, it selects the most recently modified checkpoint under `runs/`.
PyVista/VTK displays the scene. Drag to orbit, shift-drag to pan, scroll to zoom, and use
`--speed 1` for real-time playback. Appearance settings are under `visualization` in the YAML.
The final summary reports lift, drift, rotation, fingertip contacts, peaks, hold duration,
and success or failure.

Evaluation reports final task success and penetration qualification. The episode peak
penetration limit is 250 micrometers, and the final continuous-hold peak limit is
50 micrometers. Configure these under `evaluation` or override them with
`evaluate.py runs/RUN/checkpoint.pt --peak-penetration-um 250 --hold-penetration-um 50`.

Runs are saved under `runs/` with `checkpoint.pt`, `rl_config.yaml`, and TensorBoard events.
Sweeps also save `evaluation.json`. View training metrics with TensorBoard.

```sh
uv run --frozen tensorboard --logdir runs --samples_per_plugin=scalars=10000
```

Open `http://localhost:6006`. Charts use collected transitions as their step count.

## References

### Rigid-body dynamics

- [Rigid Body Dynamics I](https://www.cs.umd.edu/class/fall2022/cmsc828X/LEC/rbd1.pdf) — Ming C. Lin
- [Interactive Simulation of Rigid Body Dynamics in Computer Graphics](https://animation.rwth-aachen.de/media/papers/2012-EG-STAR_Rigid_Body_Dynamics.pdf) — Jan Bender et al.
- [Impulse-Based Dynamic Simulation of Rigid Body Systems](https://www.kuffner.org/james/software/dynamics/mirtich/mirtichThesis.pdf) — Brian Mirtich
- [Physics-Based Animation of Articulated Rigid Body Systems for Virtual Environments](https://delibra.bg.polsl.pl/dlibra/doccontent?id=12190) — Jakub Stępień
- [Real-Time Rigid Body Simulation on GPUs](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-29-real-time-rigid-body-simulation-gpus) — Takahiro Harada

### Collision detection

- [Collision Detection](https://research.ncl.ac.uk/game/mastersdegree/gametechnologies/previousinformation/physics4collisiondetection/) — Newcastle University, Physics Tutorial 4
- [The Gilbert–Johnson–Keerthi (GJK) Algorithm](https://realtimecollisiondetection.net/pubs/SIGGRAPH04_Ericson_GJK_notes.pdf) — Christer Ericson
- [Collision Detection, Contact Generation, and GPU Acceleration](https://sgvr.kaist.ac.kr/~sungeui/Collision_tutorial/Erwin.pdf) — Erwin Coumans
- [2D Rigid Body Physics and Collision Detection Using Sequential Impulses](https://www.cs.ubc.ca/~rhodin/2020_2021_CPSC_427/lectures/D_CollisionTutorial.pdf) — Tim Straubinger

### Constraints and contact solvers

- [Rigid Body Simulation II (Nonpenetration Constraints)](https://www.cs.cmu.edu/~baraff/sigcourse/notesd2.pdf) — David Baraff
- [Iterative Dynamics with Temporal Coherence](https://www.gamedevs.org/uploads/iterative-dynamics-with-temporal-coherence.pdf) — Erin Catto
- [Exploring MLCP Solvers and Featherstone](https://media.gdcvault.com/GDC2014/Presentations/Coumans_Erwin_Physics_for_Game.pdf) — Erwin Coumans
- [Constrained Particle Simulation](https://www.johnmturner.com/cvpages/sim/simProj3.html) — John Turner
- [Kinematic and Dynamic Solvers](https://forum.freecad.org/t/kinematic-dynamic-solvers/69478) — FreeCAD Forum

### Books, courses, and tutorials

- [Physics-Based Animation](https://iphys.wordpress.com/wp-content/uploads/2020/01/erleben.ea05.pdf) — Kenny Erleben et al.
- [Physically Based Modeling](https://graphics.stanford.edu/courses/cs448b-00-winter/papers/phys_model.pdf) — SIGGRAPH 1999 course notes
- [Real Time Physics](https://matthias-research.github.io/pages/publications/realtimeCoursenotes.pdf) — Matthias Müller et al.
- [Game Physics Series](https://allenchou.net/game-physics-series/) — Allen Chou
- [Game Technologies](https://research.ncl.ac.uk/game/mastersdegree/gametechnologies/) — Newcastle University
- [Computer Animation (CS 7496) Course Calendar](https://sites.cc.gatech.edu/classes/AY2017/cs7496_fall/Calendar.html) — Georgia Tech
- [Game Physics Reading List](https://perso.liris.cnrs.fr/nicolas.pronost/UUCourses/GamePhysics/literature.html) — Utrecht University
