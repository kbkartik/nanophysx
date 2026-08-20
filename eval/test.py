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
PARALLEL_ENV_COUNT = 8
PARALLEL_WORKER_COUNT = 2
THUMB_OPEN_STEPS = 10
INDEX_PUSH_STEPS = 30
REQUIRED_CUBE_DISPLACEMENT = 0.0005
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


def check_parallel_step() -> None:
    config = load_rl_config()["environment"]
    environments = ParallelEnv(config, PARALLEL_ENV_COUNT, PARALLEL_WORKER_COUNT)
    observations = environments.reset(SEED)
    actions = np.zeros(
        (PARALLEL_ENV_COUNT, environments.single_action_space.shape[0]), dtype=np.float32
    )
    observations, rewards, _, _, _ = environments.step(actions)
    environments.close()
    require(np.isfinite(observations).all(), "parallel observations are non-finite")
    require(np.isfinite(rewards).all(), "parallel rewards are non-finite")
    print(f"parallel: environments={PARALLEL_ENV_COUNT} workers={PARALLEL_WORKER_COUNT}")


def check_cube_push() -> None:
    environment = NanoPinchLiftEnv()
    environment.reset(seed=SEED)
    initial_position = environment.cube.position.copy()
    index_contact = False

    for command, count in ((THUMB_OPEN, THUMB_OPEN_STEPS), (INDEX_PUSH, INDEX_PUSH_STEPS)):
        normalized_action = action(environment, command)
        for _ in range(count):
            terminated, truncated, info = step(environment, normalized_action)
            require(not terminated and not truncated, "push scene ended early")
            index_contact = index_contact or info["index_contact"]

    displacement = environment.cube.position - initial_position
    require(index_contact, "the index finger never contacted the cube")
    require(displacement[0] > REQUIRED_CUBE_DISPLACEMENT, "the cube did not move forward")
    print(f"push: contact={index_contact} displacement_x={displacement[0]:.6f} m")


def check_pinch_lift() -> None:
    environment = NanoPinchLiftEnv()
    environment.reset(seed=SEED)
    grasp = action(environment, PINCH_LIFT)
    index_contact = False
    thumb_contact = False
    valid_pinch = False
    maximum_lift = 0.0

    for _ in range(environment.config.episode_length_steps):
        terminated, truncated, info = step(environment, grasp)
        index_contact = index_contact or info["index_contact"]
        thumb_contact = thumb_contact or info["thumb_contact"]
        valid_pinch = valid_pinch or info["valid_pinch"]
        maximum_lift = max(maximum_lift, info["lift_height"])
        if terminated or truncated:
            break

    require(index_contact and thumb_contact, "both fingers must contact the cube")
    require(valid_pinch, "the fingers never formed an opposing pinch")
    require(
        maximum_lift >= environment.config.success_lift_height,
        "the pinch did not lift the cube",
    )
    require(info["is_success"], f"pinch-lift failed: {info['failure_reason']}")
    print(f"pinch: success={info['is_success']} steps={info['step']} lift={maximum_lift:.6f} m")


if __name__ == "__main__":
    check_parallel_step()
    check_cube_push()
    check_pinch_lift()
