# `test_aba.cpp` Test Guide

This file describes the intent of each test in [`test_aba.cpp`](test_aba.cpp), plus the CSV export and visualization flow that now hangs off the same binary.

## Shared Fixtures

### Three-link ABA fixture
- World type: `ABAWorld`
- Gravity: `(0, 0, -9.81)`
- Links:
  - Link 1: mass `1.2`, half extents `(0.08, 0.08, 0.45)`
  - Link 2: mass `1.0`, half extents `(0.07, 0.07, 0.40)`
  - Link 3: mass `0.8`, half extents `(0.06, 0.06, 0.32)`
- Joint topology:
  - `parent = -1, 0, 1`
  - all three joints are revolute about `+X`
- Joint geometry:
  - link 1: `e = (0,0,0)`, `d = (0,0,-0.45)`
  - link 2: `e = (0,0,-0.45)`, `d = (0,0,-0.40)`
  - link 3: `e = (0,0,-0.40)`, `d = (0,0,-0.32)`
- Joint gains and limits:
  - joint 1: `kp=24`, `kd=4`, limits `[-1.3, 1.3]`
  - joint 2: `kp=20`, `kd=3.5`, limits `[-1.5, 1.5]`
  - joint 3: `kp=16`, `kd=3`, limits `[-1.6, 1.6]`

### Three-link Nano/RBDL fixture
- Used only for the side-by-side simulation test
- Same gravity, masses, inertias, and geometry as the three-link ABA fixture above
- Three revolute-X joints
- Nano and RBDL are driven with the same target trajectories and compared over time

## Running the Binary

Build before running:

- `cmake -S . -B build`
- `cmake --build build --target nanophysics_test_aba`

### Test mode
- Run:
  - `./build/nanophysics_test_aba`
- Behavior:
  - executes the ABA-only tests
  - executes the RBDL-backed tests when built with `NANO_HAVE_RBDL`
  - returns nonzero on failure

### CSV export mode
- Run:
  - `./build/nanophysics_test_aba --write-side-by-side-csv logs/sim_output_rbdl_vs_nano.csv`
- Behavior:
  - skips the pass/fail test runner
  - writes a 3-link ABA-vs-RBDL side-by-side simulation CSV
  - uses the same long-horizon trajectory as `rbdl_side_by_side_simulation`
- Default path:
  - `logs/sim_output_rbdl_vs_nano.csv`

## ABA-only Tests

### `initial_kinematics_finite`
- Objective: verify the default three-link fixture produces numerically valid state immediately after setup
- Checks:
  - each link world position is finite
  - each link world orientation quaternion is finite
  - each link local spatial twist is finite
- Intended behavior:
  - constructing the arm and running initial FK/twist evaluation must not produce NaNs or infinities

### `forward_dynamics_finite`
- Objective: verify `forwardDynamicsABA()` returns valid accelerations for a representative nonzero pose
- Inputs:
  - `q = [0.2, -0.1, 0.3]`
  - `qd = [0, 0, 0]`
  - `tau = [0, 0, 0]`
- Checks:
  - all returned `qdd` values are finite
- Intended behavior:
  - ABA should remain numerically stable for a displaced configuration under gravity

### `step_smoke_finite`
- Objective: verify repeated stepping preserves finite state
- Inputs:
  - `dt = 1/120`
  - `120` steps
  - target trajectories:
    - joint 1: `0.7 * sin(0.8 * t)`
    - joint 2: `0.6 * sin(1.2 * t + 0.4)`
    - joint 3: `0.5 * sin(1.6 * t + 0.9)`
- Checks each step:
  - every joint `q`, `qd`, `qdd` is finite
  - every link position, orientation, and local twist is finite
- Intended behavior:
  - normal closed-loop ABA stepping should not diverge numerically over a short run

### `no_immediate_limit_teleport`
- Objective: guard against the solver snapping joints directly to hard limits at startup
- Inputs:
  - same target trajectories as `step_smoke_finite`
  - only the first `3` steps are simulated
- Checks:
  - no joint angle is exactly at its lower or upper limit within a `1e-5` threshold
- Intended behavior:
  - early integration should evolve smoothly, not clamp to a limit immediately unless truly required

### `relative_pose_at_zero`
- Objective: verify the helper APIs for parent-to-child joint-relative transforms at zero angle
- Inputs:
  - fixture with all joint angles at `0`
  - queried joint: joint index `1` (the second link)
- Checks:
  - relative translation equals `eVector + dVector`
  - relative rotation is identity
  - `jointRelativeTranslation()` matches `jointRelativeTransform().p`
  - `jointRelativeRotation()` matches `jointRelativeTransform().q`
- Tolerances:
  - vector tolerance `1e-5`
  - quaternion tolerance `1e-5`
- Intended behavior:
  - zero-angle relative transforms should reflect the zero configuration geometry exactly

### `relative_pose_tracks_angle`
- Objective: verify the relative transform updates correctly when a joint rotates
- Inputs:
  - set joint index `1` to `pi/2`
- Checks:
  - relative rotation matches an X-axis rotation by the joint angle
  - relative translation equals `eVector + rotate(expectedRotation, dVector)`
  - translation is measurably different from the zero-angle translation
- Tolerances:
  - vector tolerance `1e-5`
  - quaternion tolerance `1e-5`
- Intended behavior:
  - both the rotation and the rotated child COM offset should track the joint angle consistently

### `joint_closure_and_smoke_step`
- Objective: verify long enough stepping preserves finite state and keeps parent/child closure error small
- Inputs:
  - `dt = 1/120`
  - `240` steps
  - target trajectories:
    - joint 1: `0.4 * sin(0.7 * t)`
    - joint 2: `0.3 * sin(1.1 * t + 0.3)`
    - joint 3: `0.2 * sin(1.6 * t + 0.5)`
- Checks:
  - all joint states remain finite
  - maximum `jointClosureError(j)` over the run stays below `1e-4`
- Intended behavior:
  - the articulation should remain geometrically self-consistent while stepping

## RBDL Comparison Tests

These tests are enabled only when `NANO_HAVE_RBDL` is compiled in.

### Common objective
- Compare Nano ABA joint accelerations against an equivalent RBDL model for the same `q`, `qd`, `tau`, and gravity
- Per-joint acceleration tolerance: `2e-3`

### `rbdl_compare_cases`
- Contains the first 9 one-shot state comparisons carried over into the unified test binary

#### Case 1: zero state, zero torque
- `q = [0, 0, 0]`
- `qd = [0, 0, 0]`
- `tau = [0, 0, 0]`
- gravity enabled
- Intended behavior:
  - baseline agreement at the nominal rest state

#### Case 2: displaced pose, zero velocity, zero torque
- `q = [0.2, -0.1, 0.3]`
- `qd = [0, 0, 0]`
- `tau = [0, 0, 0]`
- gravity enabled
- Intended behavior:
  - both models should agree on gravity-driven accelerations from an offset pose

#### Case 3: displaced pose, applied torque
- `q = [0.2, -0.1, 0.3]`
- `qd = [0, 0, 0]`
- `tau = [1.0, -0.5, 0.25]`
- gravity enabled
- Intended behavior:
  - both models should respond the same way to combined gravity and actuation

#### Case 4: moving chain under gravity
- `q = [0.3, 0.2, -0.4]`
- `qd = [0.5, -0.2, 0.4]`
- `tau = [0, 0, 0]`
- gravity enabled
- Intended behavior:
  - both models should agree in the presence of Coriolis/velocity terms plus gravity

#### Case 5: displaced pose, applied torque, zero gravity
- same `q`, `qd`, `tau` as Case 3
- gravity disabled
- Intended behavior:
  - isolate inertial response without gravity bias

#### Case 6: displaced pose, zero velocity, zero torque, zero gravity
- same `q` as Case 2
- `qd = [0, 0, 0]`
- `tau = [0, 0, 0]`
- gravity disabled
- Intended behavior:
  - confirm zero-input consistency in free space

#### Case 7: zero pose, joint 1 torque only, zero gravity
- `q = [0, 0, 0]`
- `qd = [0, 0, 0]`
- `tau = [1.0, 0, 0]`
- gravity disabled
- Intended behavior:
  - isolate coupling from actuation at joint 1

#### Case 8: zero pose, joint 2 torque only, zero gravity
- `q = [0, 0, 0]`
- `qd = [0, 0, 0]`
- `tau = [0, 1.0, 0]`
- gravity disabled
- Intended behavior:
  - isolate coupling from actuation at joint 2

#### Case 9: moving chain, zero gravity
- `q = [0.3, 0.2, -0.4]`
- `qd = [0.5, -0.2, 0.4]`
- `tau = [0, 0, 0]`
- gravity disabled
- Intended behavior:
  - compare pure velocity/inertial effects without gravity

### `rbdl_inverse_dynamics_round_trip`
- Corresponds to the inverse-dynamics round-trip case carried into the unified test binary
- Objective:
  - use RBDL inverse dynamics to compute torque for a desired acceleration, then verify Nano ABA reproduces that acceleration
- Inputs:
  - `q = [0.25, -0.15, 0.35]`
  - `qd = [0.4, -0.1, 0.3]`
  - desired `qdd = [1.2, -2.4, 3.6]`
- Check:
  - Nano ABA output matches desired `qdd` within `2e-3`
- Intended behavior:
  - the Nano and RBDL inverse/forward dynamics pair should be mutually consistent for the same articulated model

## Time-domain Nano vs RBDL Simulation Test

### `rbdl_side_by_side_simulation`
- Objective: compare three-link Nano and RBDL trajectories over time under the same control inputs
- Inputs:
  - `dt = 1/120`
  - `1200` steps (`10` seconds)
  - target trajectories:
    - joint 1: `0.7 * sin(0.8 * t)`
    - joint 2: `0.6 * sin(1.2 * t + 0.4)`
    - joint 3: `0.5 * sin(1.6 * t + 0.9)`
  - RBDL torques are computed with the same PD form used by Nano:
    - `tau = kp * (target - q) - kd * qd`
- Checks each step:
  - joint 1, joint 2, and joint 3:
    - `q` within `6e-2`
    - `qd` within `6e-2`
    - commanded torque within `5e-1`
  - link 1, link 2, and link 3:
    - world position within `8e-2`
    - world orientation quaternion within `8e-2`
- Intended behavior:
  - the two simulators should stay reasonably close over a longer closed-loop run, not just at isolated states

## Optional RBDL Behavior
- If RBDL is not available at build time, the ABA-only tests still compile and run.
- In that case, the RBDL comparison and side-by-side simulation tests are excluded from the executable.

## Visualization Flow

### `test_visualize_aba_vs_rbdl.py`
- Viewer file:
  - [`test_visualize_aba_vs_rbdl.py`](test_visualize_aba_vs_rbdl.py)
- Reads:
  - `logs/sim_output_rbdl_vs_nano.csv` by default
- Can generate the CSV automatically:
  - `python3 test_visualize_aba_vs_rbdl.py --generate`
  - This configures/builds `nanophysics_test_aba` in `build/` and runs
    `--write-side-by-side-csv`.
- What it shows:
  - 3-link ABA and RBDL chains side by side in 3D
  - joint-angle error traces
  - torque-error traces
  - live text for `q`, `dq`, and `dtau`
