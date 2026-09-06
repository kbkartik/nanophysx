from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import gymnasium as gym
import numpy as np
import yaml
from pinch_lift_scene import PinchLiftScene

import nanosim as ns

CONTACT_RESPONSE_MODES = {
    "k_matrix": ns.ContactResponseMode.K_MATRIX,
    "impulse_response_basis": ns.ContactResponseMode.IMPULSE_RESPONSE_BASIS,
}

REWARD_METRIC_NAMES = (
    "contact_pinch",
    "lift",
    "cube_xy_drift",
    "residual_action_squared",
    "joint_velocity_squared",
    "success_event",
    "failure_event",
)
REWARD_TERM_NAMES = (
    "contact_pinch",
    "lift",
    "cube_xy_drift_penalty",
    "residual_action_penalty",
    "joint_velocity_penalty",
    "step_penalty",
    "success_bonus",
    "failure_penalty",
    "total",
)


def load_rl_config(path: Path | None = None) -> dict:
    path = path or Path(__file__).with_name("rl_config.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def unit_quaternion(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    return quaternion / np.linalg.norm(quaternion)


def positive_float(value: object, name: str) -> float:
    converted = float(value)
    if not np.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return converted


class NanoPinchLiftEnv(gym.Env[np.ndarray, np.ndarray]):
    """Pinch a cube between two fingers and lift it from the ground."""

    metadata: ClassVar = {"render_modes": []}

    def __init__(self, config: dict | None = None) -> None:
        values = load_rl_config()["environment"] if config is None else config
        self.config = SimpleNamespace(**values)
        solver_name = str(self.config.solver).lower()
        solver_types = {"pgs": ns.SolverType.PGS, "tgs": ns.SolverType.TGS}
        if solver_name not in solver_types:
            raise ValueError("solver must be 'pgs' or 'tgs'")
        self.scene = PinchLiftScene(
            self.config.contact_sensor_link_names,
            solver_types[solver_name],
            self.config.pgs_position_iterations,
            self.config.pgs_velocity_iterations,
            self.config.tgs_position_iterations,
            self.config.tgs_velocity_iterations,
            CONTACT_RESPONSE_MODES[self.config.contact_response_mode],
        )
        self.simulation = self.scene.simulation
        self.hand = self.scene.hand
        self.cube = self.scene.cube

        self.dof_names = self.scene.dof_names
        self.position_lower = np.asarray(self.hand.position_lower, dtype=np.float32)
        self.position_upper = np.asarray(self.hand.position_upper, dtype=np.float32)
        self.position_range = self.position_upper - self.position_lower
        self.physics_dt = float(self.simulation.physics_dt)
        self.decimation = self.config.decimation
        self.dt = self.physics_dt * self.decimation
        self.contact_force_observation_scale = positive_float(
            self.config.contact_force_observation_scale, "contact_force_observation_scale"
        )
        self.contact_force_reward_scale = positive_float(
            self.config.contact_force_reward_scale, "contact_force_reward_scale"
        )
        self.cube_xy_drift_kernel_width = positive_float(
            self.config.cube_xy_drift_kernel_width, "cube_xy_drift_kernel_width"
        )

        raw_normal_force_w, raw_contact_positions_w = self.scene.contact_sensor_values()
        self.normal_force_w = np.zeros_like(raw_normal_force_w)
        self.contact_force_metric_names = tuple(
            f"{link_name}_magnitude" for link_name in self.config.contact_sensor_link_names
        )
        self.contact_force_magnitudes = np.zeros(raw_normal_force_w.shape[0], dtype=np.float32)
        self.contact_positions_w = raw_contact_positions_w.copy()
        self.normal_force_samples_w = np.zeros(
            (self.scene.contact_force_history_length,) + raw_normal_force_w.shape,
            dtype=np.float32,
        )
        self.normal_force_sample_index = 0

        dof_count = self.position_lower.size
        self.action_space = gym.spaces.Box(-1.0, 1.0, (dof_count,), dtype=np.float32)
        observation_bounds = np.concatenate(
            (
                np.ones(dof_count),
                np.ones(dof_count),
                np.full(3, self.config.observation_position_bound),
                np.ones(4),
                np.full(3, self.config.observation_linear_velocity_bound),
                np.full(3, self.config.observation_angular_velocity_bound),
                np.ones(3),
                np.ones(3),
                np.ones(dof_count),
            )
        ).astype(np.float32)
        self.observation_space = gym.spaces.Box(
            -observation_bounds, observation_bounds, dtype=np.float32
        )

        self.default_joint_positions = np.asarray(
            self.hand.joint_positions, dtype=np.float32
        ).copy()
        self.zero_joint_velocities = np.zeros(dof_count, dtype=np.float32)
        self.default_cube_position_w = np.asarray(self.cube.position, dtype=np.float32).copy()
        # Orientation suffix _w means the body orientation is expressed in W;
        # mathematically this quaternion is q_WB (body components -> world).
        self.default_cube_orientation_w = np.asarray(self.cube.orientation, dtype=np.float32).copy()
        self.zero_linear_velocity_w = np.zeros(3, dtype=np.float32)
        self.zero_angular_velocity_w = np.zeros(3, dtype=np.float32)
        self.accumulated_action = np.zeros(dof_count, dtype=np.float32)
        self.reward_metrics = np.zeros(len(REWARD_METRIC_NAMES), dtype=np.float32)
        self.reward_terms = np.zeros(len(REWARD_TERM_NAMES), dtype=np.float32)
        self.clear_contact_sensor()
        self.reset_episode()
        self.last_observation = self.observation()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.simulation.clear_transient_state()
        self.hand.set_joint_state(self.default_joint_positions, self.zero_joint_velocities)
        self.hand.set_joint_position_targets(self.default_joint_positions)
        self.cube.set_state(
            self.default_cube_position_w,
            self.default_cube_orientation_w,
            self.zero_linear_velocity_w,
            self.zero_angular_velocity_w,
        )
        self.accumulated_action.fill(0.0)
        self.clear_contact_sensor()
        self.reset_episode()
        self.last_observation = self.observation()
        return self.last_observation.copy(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action, targets = self.action_targets(action)
        self.hand.set_joint_position_targets(targets)
        status = ns.StepStatus.OK
        for _ in range(self.decimation):
            status = self.simulation.step()
            if status != ns.StepStatus.OK:
                self.clear_contact_sensor()
                break
            self.update_contact_sensor()
        self.contact_force_magnitudes[:] = np.linalg.norm(self.normal_force_w, axis=1)
        self.episode_step += 1

        if status != ns.StepStatus.OK:
            return self.failed_step()
        observation = self.observation()
        if not self.observation_space.contains(observation):
            return self.failed_step()

        lift_height = float(self.cube.position[2] - self.reset_cube_position_w[2])
        cube_xy_displacement = float(
            np.linalg.norm(self.cube.position[:2] - self.reset_cube_position_w[:2])
        )
        cube_xy_drift_penalty = self.cube_xy_drift_potential(cube_xy_displacement)
        is_success, failure_reason, terminated, truncated = self.termination(lift_height)
        newly_successful = is_success and not self.episode_success
        self.episode_success = self.episode_success or is_success
        reward = self.reward(
            action, lift_height, cube_xy_drift_penalty, newly_successful, failure_reason
        )
        if not np.isfinite(reward):
            return self.failed_step()

        self.lift_height = lift_height
        if failure_reason == "none":
            self.last_observation = observation.copy()
        info = self.info(
            failure_reason,
            lift_height,
            cube_xy_displacement,
            cube_xy_drift_penalty,
        )
        return observation, reward, terminated, truncated, info

    # Observations

    def observation(self) -> np.ndarray:
        joint_positions = np.asarray(self.hand.joint_positions, dtype=np.float32)
        normalized_positions = np.clip(
            2.0 * (joint_positions - self.position_lower) / self.position_range - 1.0,
            -1.0,
            1.0,
        )
        normalized_velocities = self.normalized_joint_velocities()

        cube_position_w = np.asarray(self.cube.position, dtype=np.float32)
        cube_orientation_w = unit_quaternion(self.cube.orientation)  # q_WB, [w, x, y, z].
        if cube_orientation_w[0] < 0.0:
            cube_orientation_w *= -1.0
        normalized_contact_forces_w = self.normalized_contact_forces()

        # Layout: normalized joint q, normalized joint qd, p_WB [m], q_WB
        # [w, x, y, z], v_WB [m/s], omega_WB [rad/s], two contact forces
        # resolved in W, then the previous normalized action.
        return np.ascontiguousarray(
            np.concatenate(
                (
                    normalized_positions,
                    normalized_velocities,
                    cube_position_w,
                    np.clip(cube_orientation_w, -1.0, 1.0),
                    self.cube.linear_velocity,
                    self.cube.angular_velocity,
                    normalized_contact_forces_w[0],
                    normalized_contact_forces_w[1],
                    self.accumulated_action,
                )
            ),
            dtype=np.float32,
        )

    def normalized_contact_forces(self) -> np.ndarray:
        return np.clip(self.normal_force_w * self.contact_force_observation_scale, -1.0, 1.0)

    def normalized_joint_velocities(self) -> np.ndarray:
        joint_velocities = np.asarray(self.hand.joint_velocities, dtype=np.float32)
        return np.clip(joint_velocities * (1.0 / self.scene.max_joint_velocity), -1.0, 1.0)

    # Actions

    def action_targets(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(f"action must have shape {self.action_space.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action must contain only finite values")
        action = np.ascontiguousarray(np.clip(action, -1.0, 1.0), dtype=np.float32)
        self.accumulated_action[:] = np.clip(
            self.accumulated_action + self.config.residual_action_coefficient * action,
            -1.0,
            1.0,
        )
        targets = np.ascontiguousarray(
            self.position_lower + 0.5 * (self.accumulated_action + 1.0) * self.position_range,
            dtype=np.float32,
        )
        return action, targets

    # Rewards

    def reward(
        self,
        action: np.ndarray,
        lift_height: float,
        cube_xy_drift_penalty: float,
        newly_successful: bool,
        failure_reason: str,
    ) -> float:
        normalized_joint_velocities = self.normalized_joint_velocities()
        contact_pinch = self.contact_pinch_potential()
        lift = float(np.clip(lift_height / self.config.success_lift_height, 0.0, 1.0))
        residual_action_squared = float(np.dot(action, action))
        joint_velocity_squared = float(
            np.dot(normalized_joint_velocities, normalized_joint_velocities)
        )
        failure_event = failure_reason != "none"
        self.reward_metrics[:] = (
            contact_pinch,
            lift,
            cube_xy_drift_penalty,
            residual_action_squared,
            joint_velocity_squared,
            float(newly_successful),
            float(failure_event),
        )

        contact_pinch_term = self.dt * self.config.reward_contact_pinch * contact_pinch
        lift_term = self.dt * self.config.reward_lift_height * lift
        cube_xy_drift_term = (
            -self.dt * self.config.reward_cube_xy_drift_penalty * cube_xy_drift_penalty
        )
        residual_action_term = (
            -self.dt * self.config.reward_residual_action_penalty * residual_action_squared
        )
        joint_velocity_term = (
            -self.dt * self.config.reward_joint_velocity_penalty * joint_velocity_squared
        )
        step_term = -self.dt * self.config.reward_step_penalty
        success_term = self.config.reward_success_bonus * float(newly_successful)
        failure_term = -self.config.reward_failure_penalty * float(failure_event)
        reward = sum(
            (
                contact_pinch_term,
                lift_term,
                cube_xy_drift_term,
                residual_action_term,
                joint_velocity_term,
                step_term,
                success_term,
                failure_term,
            )
        )
        self.reward_terms[:] = (
            contact_pinch_term,
            lift_term,
            cube_xy_drift_term,
            residual_action_term,
            joint_velocity_term,
            step_term,
            success_term,
            failure_term,
            reward,
        )
        return float(reward)

    def cube_xy_drift_potential(self, cube_xy_displacement: float) -> float:
        return float(np.tanh(cube_xy_displacement / self.cube_xy_drift_kernel_width))

    def contact_pinch_potential(self) -> float:
        force_magnitudes = np.linalg.norm(self.normal_force_w, axis=1)
        if np.any(force_magnitudes <= np.finfo(np.float32).eps):
            return 0.0
        contact_activation = np.tanh(force_magnitudes / self.contact_force_reward_scale)
        force_opposition = np.clip(
            -np.dot(self.normal_force_w[0], self.normal_force_w[1])
            / (force_magnitudes[0] * force_magnitudes[1]),
            0.0,
            1.0,
        )
        return float(np.min(contact_activation) * force_opposition)

    # Terminations

    def termination(self, lift_height: float) -> tuple[bool, str, bool, bool]:
        cube_position_w = np.asarray(self.cube.position, dtype=np.float32)
        failure_reason = self.failure_reason(cube_position_w)
        is_success = failure_reason == "none" and lift_height >= self.config.success_lift_height
        terminated = failure_reason != "none"
        truncated = not terminated and self.episode_step >= self.config.episode_length_steps
        return is_success, failure_reason, terminated, truncated

    def failure_reason(self, cube_position_w: np.ndarray) -> str:
        displacement = float(np.linalg.norm(cube_position_w - self.reset_cube_position_w))
        if displacement > self.config.workspace_radius:
            return "workspace_escape"
        if cube_position_w[2] < self.config.minimum_cube_center_height:
            return "cube_below_minimum_height"
        return "none"

    # Miscellaneous

    def clear_contact_sensor(self) -> None:
        self.normal_force_samples_w.fill(0.0)
        self.normal_force_sample_index = 0
        self.normal_force_w.fill(0.0)
        self.contact_force_magnitudes.fill(0.0)
        self.contact_positions_w.fill(np.nan)

    def update_contact_sensor(self) -> None:
        raw_normal_force_w, contact_positions_w = self.scene.contact_sensor_values()
        self.normal_force_samples_w[self.normal_force_sample_index] = raw_normal_force_w
        self.normal_force_sample_index = (
            self.normal_force_sample_index + 1
        ) % self.scene.contact_force_history_length
        self.normal_force_w[:] = np.mean(self.normal_force_samples_w, axis=0)
        self.contact_positions_w[:] = contact_positions_w

    def reset_episode(self) -> None:
        self.episode_step = 0
        self.episode_success = False
        self.reward_metrics.fill(0.0)
        self.reward_terms.fill(0.0)
        self.reset_cube_position_w = np.asarray(self.cube.position, dtype=np.float32).copy()
        self.lift_height = 0.0

    def info(
        self,
        failure_reason: str,
        lift_height: float,
        cube_xy_displacement: float,
        cube_xy_drift_penalty: float,
    ) -> dict:
        return {
            "is_success": self.episode_success,
            "failure_reason": failure_reason,
            "lift_height": lift_height,
            "cube_xy_displacement": cube_xy_displacement,
            "cube_xy_drift_penalty": cube_xy_drift_penalty,
            "contact_pinch": self.contact_pinch_potential(),
            "contact_force_magnitudes": self.contact_force_magnitudes,
            "reward_metrics": self.reward_metrics,
            "reward_terms": self.reward_terms,
            "step": self.episode_step,
        }

    def failed_step(self) -> tuple[np.ndarray, float, bool, bool, dict]:
        reward = -self.config.reward_failure_penalty
        self.contact_force_magnitudes.fill(0.0)
        self.reward_metrics[:] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        self.reward_terms[:] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, reward, reward)
        info = {
            "is_success": self.episode_success,
            "failure_reason": "non_finite_state",
            "lift_height": self.lift_height,
            "contact_force_magnitudes": self.contact_force_magnitudes,
            "reward_metrics": self.reward_metrics,
            "reward_terms": self.reward_terms,
            "step": self.episode_step,
        }
        return (
            self.last_observation.copy(),
            reward,
            True,
            False,
            info,
        )
