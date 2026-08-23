from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np


def load_module(name: str, path: str | Path) -> None:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


extension_path = os.environ.get("NANOSIM_EXTENSION")
if extension_path:
    load_module("_nano_pinch_lift", extension_path)
load_module("pinch_lift_env", Path(__file__).with_name("pinch_lift_env.py"))

from parallel_env import ParallelEnv
from pinch_lift_env import NanoPinchLiftEnv, load_rl_config

SEED = 1
SOLVERS = ("pgs", "tgs")
PARALLEL_ENV_COUNT = 8
PARALLEL_WORKER_COUNT = 2
THUMB_OPEN_STEPS = 10
INDEX_PUSH_STEPS = 30
REQUIRED_CUBE_DISPLACEMENT = 0.0005
REQUIRED_CONTACT_PINCH = 0.9
THUMB_OPEN = {
    "thumb_cmc_flexion": 1.0,
    "thumb_mcp_flexion": 1.0,
    "thumb_ip_flexion": 1.0,
}
INDEX_PUSH = {
    "index_mcp_flexion": 1.0,
    "index_pip_flexion": 1.0,
    "index_dip_flexion": 1.0,
}
PINCH_LIFT = {
    "index_mcp_abduction": -0.5,
    "index_mcp_flexion": 0.75,
    "index_pip_flexion": 0.75,
    "index_dip_flexion": 0.5,
    "thumb_cmc_opposition": 0.5,
    "thumb_mcp_flexion": -0.5,
    "thumb_ip_flexion": -1.0,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def action(environment: NanoPinchLiftEnv, commands: dict[str, float]) -> np.ndarray:
    values = np.zeros(environment.action_space.shape, dtype=np.float32)
    for name, value in commands.items():
        require(name in environment.dof_names, f"unknown active DOF: {name}")
        require(-1.0 <= value <= 1.0, f"action for {name} must be in [-1, 1]")
        values[environment.dof_names.index(name)] = value
    return values


def step(environment: NanoPinchLiftEnv, command: np.ndarray) -> tuple[bool, bool, dict]:
    observation, reward, terminated, truncated, info = environment.step(command)
    require(environment.observation_space.contains(observation), "invalid observation")
    require(np.isfinite(reward), "non-finite reward")
    return terminated, truncated, info


def solver_config(solver: str) -> dict:
    config = load_rl_config()["environment"]
    config["solver"] = solver
    return config


def check_parallel_step(solver: str) -> None:
    config = solver_config(solver)
    environments = ParallelEnv(config, PARALLEL_ENV_COUNT, PARALLEL_WORKER_COUNT)
    observations = environments.reset(SEED)
    actions = np.zeros(
        (PARALLEL_ENV_COUNT, environments.single_action_space.shape[0]), dtype=np.float32
    )
    observations, rewards, _, _, _ = environments.step(actions)
    environments.close()
    require(np.isfinite(observations).all(), "parallel observations are non-finite")
    require(np.isfinite(rewards).all(), "parallel rewards are non-finite")
    print(
        f"parallel: solver={solver} environments={PARALLEL_ENV_COUNT} "
        f"workers={PARALLEL_WORKER_COUNT}"
    )


def check_cube_push(solver: str) -> None:
    environment = NanoPinchLiftEnv(solver_config(solver))
    environment.reset(seed=SEED)
    initial_position = environment.cube.position.copy()

    for command, count in ((THUMB_OPEN, THUMB_OPEN_STEPS), (INDEX_PUSH, INDEX_PUSH_STEPS)):
        normalized_action = action(environment, command)
        for _ in range(count):
            terminated, truncated, _ = step(environment, normalized_action)
            require(not terminated and not truncated, "push scene ended early")

    displacement = environment.cube.position - initial_position
    require(displacement[0] > REQUIRED_CUBE_DISPLACEMENT, "the cube did not move forward")
    print(f"push: solver={solver} displacement_x={displacement[0]:.6f} m")


def check_pinch_lift(solver: str) -> None:
    environment = NanoPinchLiftEnv(solver_config(solver))
    observation, _ = environment.reset(seed=SEED)
    grasp = action(environment, PINCH_LIFT)
    reset_cube_position = environment.cube.position.copy()
    maximum_lift = 0.0
    maximum_contact_pinch = 0.0
    maximum_cube_xy_displacement = 0.0
    contact_observation_stop = observation.size - environment.action_space.shape[0]
    contact_observation_start = contact_observation_stop - environment.normal_force_w.size
    require(
        np.all(observation[contact_observation_start:contact_observation_stop] == 0.0),
        "contact-force observations must be zero after reset",
    )
    require(
        environment._cube_xy_drift_potential(0.0) == 0.0,
        "cube XY drift must have zero penalty at the reset position",
    )

    for _ in range(environment.config.episode_length_steps):
        observation, reward, terminated, truncated, info = environment.step(grasp)
        require(environment.observation_space.contains(observation), "invalid observation")
        require(np.isfinite(reward), "non-finite reward")
        maximum_lift = max(maximum_lift, info["lift_height"])
        maximum_contact_pinch = max(maximum_contact_pinch, info["contact_pinch"])
        expected_cube_xy_displacement = float(
            np.linalg.norm(environment.cube.position[:2] - reset_cube_position[:2])
        )
        expected_cube_xy_drift_penalty = np.tanh(
            expected_cube_xy_displacement / environment.config.cube_xy_drift_kernel_width
        )
        require(
            np.isclose(info["cube_xy_displacement"], expected_cube_xy_displacement),
            "cube XY displacement does not use the reset XY position",
        )
        require(
            np.isclose(info["cube_xy_drift_penalty"], expected_cube_xy_drift_penalty),
            "cube XY drift penalty does not match its configured potential",
        )
        maximum_cube_xy_displacement = max(
            maximum_cube_xy_displacement, info["cube_xy_displacement"]
        )
        observed_contact_forces = observation[
            contact_observation_start:contact_observation_stop
        ].reshape(environment.normal_force_w.shape)
        expected_contact_forces = np.clip(
            environment.normal_force_w * environment.config.contact_force_observation_scale,
            -1.0,
            1.0,
        )
        require(
            np.allclose(observed_contact_forces, expected_contact_forces),
            "observation does not contain the normalized fingertip contact forces",
        )
        if terminated or truncated:
            break

    require(
        maximum_contact_pinch > REQUIRED_CONTACT_PINCH,
        f"the {solver} pinch did not establish opposing contact",
    )
    require(
        maximum_lift >= environment.config.success_lift_height,
        f"the {solver} pinch reached a maximum lift of {maximum_lift:.6f} m, "
        f"below the required {environment.config.success_lift_height:.6f} m",
    )
    require(info["is_success"], f"pinch-lift failed: {info['failure_reason']}")
    print(
        f"pinch: solver={solver} success={info['is_success']} "
        f"steps={info['step']} lift={maximum_lift:.6f} m "
        f"xy_drift={maximum_cube_xy_displacement:.6f} m contact={maximum_contact_pinch:.3f}"
    )


if __name__ == "__main__":
    for solver in SOLVERS:
        check_parallel_step(solver)
        check_cube_push(solver)
        check_pinch_lift(solver)
