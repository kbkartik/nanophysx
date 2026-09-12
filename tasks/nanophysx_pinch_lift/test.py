from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from parallel_env import ParallelEnv
from pinch_lift_env import (
    REWARD_METRIC_NAMES,
    REWARD_TERM_NAMES,
    NanoPinchLiftEnv,
    load_rl_config,
)

rl_config = load_rl_config()
training_config = SimpleNamespace(**rl_config["training"])
test_config = SimpleNamespace(**rl_config["test"])
contact_sensor_count = len(rl_config["environment"]["contact_sensor_link_names"])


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
    check_reward_data(reward, info)
    return terminated, truncated, info


def check_reward_data(reward: float, info: dict) -> None:
    contact_force_magnitudes = info["contact_force_magnitudes"]
    reward_metrics = info["reward_metrics"]
    reward_terms = info["reward_terms"]
    require(
        contact_force_magnitudes.shape == (contact_sensor_count,),
        "invalid contact-force magnitudes",
    )
    require(np.isfinite(contact_force_magnitudes).all(), "non-finite contact-force magnitude")
    require(np.all(contact_force_magnitudes >= 0.0), "negative contact-force magnitude")
    require(reward_metrics.shape == (len(REWARD_METRIC_NAMES),), "invalid reward metrics")
    require(reward_terms.shape == (len(REWARD_TERM_NAMES),), "invalid reward terms")
    require(np.isfinite(reward_metrics).all(), "non-finite reward metric")
    require(np.isfinite(reward_terms).all(), "non-finite reward term")
    require(np.isclose(reward_terms[-1], reward), "total reward term does not match reward")
    require(np.isclose(np.sum(reward_terms[:-1]), reward), "reward terms do not sum to reward")


def solver_config(solver: str) -> dict:
    config = rl_config["environment"].copy()
    config["solver"] = solver
    return config


def check_parallel_step(solver: str) -> None:
    config = solver_config(solver)
    environments = ParallelEnv(config, training_config.num_envs, training_config.num_workers)
    observations = environments.reset(training_config.seed)
    actions = np.zeros(
        (training_config.num_envs, environments.single_action_space.shape[0]), dtype=np.float32
    )
    observations, rewards, _, _, info = environments.step(actions)
    environments.close()
    require(np.isfinite(observations).all(), "parallel observations are non-finite")
    require(np.isfinite(rewards).all(), "parallel rewards are non-finite")
    require(
        info["contact_force_magnitudes"].shape == (training_config.num_envs, contact_sensor_count),
        "invalid parallel contact-force magnitudes",
    )
    require(
        np.isfinite(info["contact_force_magnitudes"]).all(),
        "non-finite parallel contact-force magnitude",
    )
    require(
        info["reward_metrics"].shape == (training_config.num_envs, len(REWARD_METRIC_NAMES)),
        "invalid parallel reward metrics",
    )
    require(
        info["reward_terms"].shape == (training_config.num_envs, len(REWARD_TERM_NAMES)),
        "invalid parallel reward terms",
    )
    require(np.isfinite(info["reward_metrics"]).all(), "non-finite parallel reward metric")
    require(np.isfinite(info["reward_terms"]).all(), "non-finite parallel reward term")
    require(
        np.allclose(info["reward_terms"][:, -1], rewards),
        "parallel total reward terms do not match rewards",
    )
    require(
        np.allclose(np.sum(info["reward_terms"][:, :-1], axis=1), rewards),
        "parallel reward terms do not sum to rewards",
    )
    print(
        f"parallel: solver={solver} environments={training_config.num_envs} "
        f"workers={training_config.num_workers}"
    )


def check_cube_push(solver: str) -> None:
    environment = NanoPinchLiftEnv(solver_config(solver))
    environment.reset(seed=training_config.seed)
    initial_position = environment.sim.rigid_body_position.copy()

    for command, count in (
        (test_config.thumb_open, test_config.thumb_open_steps),
        (test_config.index_push, test_config.index_push_steps),
    ):
        normalized_action = action(environment, command)
        for _ in range(count):
            terminated, truncated, _ = step(environment, normalized_action)
            require(not terminated and not truncated, "push scene ended early")

    displacement = environment.sim.rigid_body_position - initial_position
    require(
        displacement[0] > test_config.required_cube_displacement, "the cube did not move forward"
    )
    print(f"push: solver={solver} displacement_x={displacement[0]:.6f} m")


def check_pinch_lift(solver: str) -> None:
    environment = NanoPinchLiftEnv(solver_config(solver))
    observation, _ = environment.reset(seed=training_config.seed)
    is_success, failure_reason, terminated, truncated = environment.termination(
        environment.config.success_lift_height, environment.sim.rigid_body_position
    )
    require(is_success and failure_reason == "none", "lift threshold must indicate success")
    require(not terminated and not truncated, "success must not end an episode")
    grasp = action(environment, test_config.pinch_lift)
    reset_cube_position_w = environment.sim.rigid_body_position.copy()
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
        environment.cube_xy_drift_potential(0.0) == 0.0,
        "cube XY drift must have zero penalty at the reset position",
    )

    for _ in range(environment.config.episode_length_steps):
        observation, reward, terminated, truncated, info = environment.step(grasp)
        require(environment.observation_space.contains(observation), "invalid observation")
        require(np.isfinite(reward), "non-finite reward")
        check_reward_data(reward, info)
        maximum_lift = max(maximum_lift, info["lift_height"])
        maximum_contact_pinch = max(maximum_contact_pinch, info["contact_pinch"])
        expected_cube_xy_displacement = float(
            np.linalg.norm(environment.sim.rigid_body_position[:2] - reset_cube_position_w[:2])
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
        expected_contact_force_magnitudes = np.linalg.norm(environment.normal_force_w, axis=1)
        require(
            np.allclose(observed_contact_forces, expected_contact_forces),
            "observation does not contain the normalized fingertip contact forces",
        )
        require(
            np.allclose(info["contact_force_magnitudes"], expected_contact_force_magnitudes),
            "contact-force magnitudes do not match the fingertip sensors",
        )
        if terminated or truncated:
            break

    require(
        maximum_contact_pinch > test_config.required_contact_pinch,
        f"the {solver} pinch did not establish opposing contact",
    )
    if maximum_lift < environment.config.success_lift_height:
        print(
            f"the {solver} pinch reached a maximum lift of {maximum_lift:.6f} m, "
            f"below the required {environment.config.success_lift_height:.6f} m"
        )
    if not info["is_success"]:
        print(f"pinch-lift failed: {info['failure_reason']}")
    print(
        f"pinch: solver={solver} success={info['is_success']} "
        f"steps={info['step']} lift={maximum_lift:.6f} m "
        f"xy_drift={maximum_cube_xy_displacement:.6f} m contact={maximum_contact_pinch:.3f}"
    )


if __name__ == "__main__":
    for solver in test_config.solvers:
        check_parallel_step(solver)
        check_cube_push(solver)
        check_pinch_lift(solver)
