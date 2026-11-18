# Features explicitly out of nanoSim scope

This document collects the production-scale and task-irrelevant features that are intentionally
excluded from nanoSim's PhysX-style engine. These exclusions do not count as pending parity
for the fixed hand/cube environment described in [AGENTS.md](AGENTS.md).

## PhysX features explicitly out of scope

1. **General scene management and collision filtering.** `stepSimulation()` handles one hand articulation, one cube, and one ground plane. Dynamic actor management, aggregates, filter shaders, pair flags, triggers, contact-manager lifecycles, and scene-wide broad phases are excluded.
2. **Sweep CCD and speculative contacts.** Time-of-impact sweeps, resweeps, and velocity-based contact distance inflation are excluded. Fixed contact and rest offsets remain in scope.
3. **Rigid kinematic actors and kinematic targets.** The task has no scripted moving fixtures, so target-driven rigid body motion and the resulting contact velocities are excluded.
4. **Contact target velocity and contact-modification hooks.** Conveyor surfaces and callbacks that change contact points, normals, separation, impulse limits, inverse-mass scales, or surface velocity before solving are excluded.
5. **Articulation acceleration drives.** nanoSim uses implicit force drives. Acceleration drives that compensate for link inertia are excluded.
6. **Other articulation joint types.** nanoSim supports only revolute articulation joints. Fixed, prismatic, spherical, revolute-unwrapped, and configurable six-axis joints are out of scope. Reusable joint/constraint rows between independently moving participants are excluded.
7. **Articulation tendons, mimic joints, and loop constraints.** The hand uses no spatial or fixed tendons, mimic joints, or closed kinematic loops.
8. **GPU/CUDA physics.** GPU collision detection, articulation dynamics, constraint solving, and simulation control are excluded.
9. **SIMD and wide-lane solver optimization.** Vector intrinsics, batched contact preparation, block solver layouts, prefetching, and platform-specific vector code are excluded.
10. **Island management, batching, and parallel task scheduling.** The fixed scene does not require activation islands, solver batches, multithreaded dispatch, or task dependency graphs.
11. **Deformable surfaces and volumes.** Tetrahedral simulation, deformable attachments, element filters, skinning, and deformable materials are excluded.
12. **Particle simulation.** Particle-based solids, fluids, and cloth are excluded.
13. **Vehicle simulation.** Wheels, tires, suspension, steering, braking, drivetrains, road queries, and vehicle constraints are excluded.
14. **Character controllers.** Swept capsule and box controllers, obstacle handling, behavior callbacks, and controller management are excluded.
15. **Collision geometry outside the box/capsule scope and asset cooking.** Sphere, cylinder, cone, ellipsoid, general plane actors, convex meshes, triangle meshes, tetrahedron meshes, heightfields, signed-distance fields, BVHs, custom geometry, mesh validation, and cooking are excluded. Box and capsule are the only body collision primitives retained in nanoSim; the one fixed infinite plane remains only as the current environment's ground boundary.
16. **Compound and locally offset collision shapes.** Each body or articulation link is limited to one collision shape centered on its body frame, which is also its center-of-mass frame. Multiple shapes, shape-local poses, compound mass aggregation, center-of-mass shifting, and parallel-axis inertia accumulation are excluded.
17. **Scene queries and spatial pruning.** Raycasts, overlaps, sweeps, pruning structures, query caches, and independent query updates are excluded.
18. **Serialization, reflection metadata, and debugging telemetry.** Binary and XML scene serialization, generated metadata, and remote physics debugging tools are excluded.
19. **Production platform and tooling infrastructure.** Custom allocators, error handling infrastructure, file buffers, OS wrappers, platform-specific builds, profiling, API metadata generation, and production validation and reporting are excluded.
20. **Sleeping, waking, and low-energy stabilization.** nanoSim intentionally advances the hand and cube every step. Wake counters, sleep thresholds, wake propagation, and PhysX's optional momentum-losing stabilization pass are unnecessary for this fixed, small RL environment.
21. **Automatic articulation self-collision pair derivation and generic filtering.** The fixed hand model explicitly lists every required physical index-link/thumb-link pair. Automatically deriving non-adjacent eligible pairs, maintaining them after arbitrary topology changes, and exposing generic suppression/filter rules are excluded.

## Additional exclusions from engine parity

- General multi-model interaction, motion-capture bodies, and solver reordering.
- Contact bitmasks, generic include/exclude pair tables, parent filtering, and custom collider tables.
- Callbacks and plugins for control, passive forces, and sensors.
- Connect, weld, joint coupling, tendon coupling, and flex equality constraints, including
  enabling or disabling them at runtime.
- Tendon wrapping sites, pulleys, tendon limits, and tendon friction.
- Mesh hull generation and convex decomposition.
- Finite-element forces.
- Adhesion, site, body, tendon, slider-crank, muscle, and detailed DC-motor actuators.
- Delayed controls, general control and sensor history, and actuator plugins. The pinch-and-lift
  task keeps its short force and wrench histories.
- General geometry-distance queries, rangefinders, camera projection, and tactile/SDF sensors.
- Cameras, lights, textures, rendering materials, skins, visual scenes, UI, and interactive
  perturbation tools.
- General MJCF and URDF parsing, defaults expansion, virtual file systems, resource caches,
  keyframes, and name/hash lookup infrastructure. The [Python MJCF loader](src/sim/mjcf.py)
  validates the fixed pinch-and-lift scene and retains its topology, joint ranges, and collision
  pairs. This input adapter is specific to that model and falls outside core physics parity.
- Finite-difference transition Jacobians, inverse-dynamics derivatives, analytic whole-pipeline
  derivatives, and optimal-control tooling.
- Full sparse storage formats, supernodes, sparse symbolic analysis, and no-fill production
  factorization remain deferred performance work.

## Scope consequence

These exclusions do not count as pending parity. A scalar, single-environment CPU implementation is
acceptable. The goal is a simple, educational, and readable API that implements the required math
and features without reproducing the full PhysX API. For the PhysX-style engine, correctness of one
centered box or capsule per body or link, the fixed ground boundary, manifolds, PGS, TGS, rigid bodies,
and revolute articulations is the target.
