from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import _nano_pinch_lift as _binding
import gymnasium as gym
import numpy as np
import yaml

CONTACT_FORCE_HISTORY_LENGTH = 3


def load_rl_config(path: Path | None = None) -> dict:
    path = path or Path(__file__).with_name("rl_config.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _unit_quaternion(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    return quaternion / np.linalg.norm(quaternion)


def _positive_iteration_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(value: object, name: str) -> float:
    converted = float(value)
    if not np.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return converted


class NanoPinchLiftEnv(gym.Env[np.ndarray, np.ndarray]):
    """Pinch a cube between two fingers and lift it from the ground."""

    metadata: ClassVar = {"render_modes": []}

    def __init__(self, config: dict | None = None, *, terminate_on_success: bool = True) -> None:
        values = load_rl_config()["environment"] if config is None else config
        self.config = SimpleNamespace(**values)
        self._terminate_on_success = terminate_on_success
        solver_name = str(self.config.solver).lower()
        solver_types = {"pgs": _binding.SolverType.PGS, "tgs": _binding.SolverType.TGS}
        if solver_name not in solver_types:
            raise ValueError("solver must be 'pgs' or 'tgs'")
        self._core = _binding.NanoPinchLiftCore(
            self.config.contact_sensor_link_names,
            solver_types[solver_name],
            _positive_iteration_count(
                self.config.pgs_position_iterations, "pgs_position_iterations"
            ),
            _positive_iteration_count(
                self.config.pgs_velocity_iterations, "pgs_velocity_iterations"
            ),
            _positive_iteration_count(
                self.config.tgs_position_iterations, "tgs_position_iterations"
            ),
            _positive_iteration_count(
                self.config.tgs_velocity_iterations, "tgs_velocity_iterations"
            ),
        )
        self.hand = self._core.hand
        self.cube = self._core.cube

        self.dof_names = tuple(_binding.hand_dof_names)
        self._position_lower = np.asarray(self.hand.position_lower, dtype=np.float32)
        self._position_upper = np.asarray(self.hand.position_upper, dtype=np.float32)
        self._position_range = self._position_upper - self._position_lower
        self.physics_dt = float(self._core.physics_dt)
        self._decimation = _positive_iteration_count(self.config.decimation, "decimation")
        self.dt = self.physics_dt * self._decimation
        self._contact_force_observation_scale = _positive_float(
            self.config.contact_force_observation_scale, "contact_force_observation_scale"
        )
        self._contact_force_reward_scale = _positive_float(
            self.config.contact_force_reward_scale, "contact_force_reward_scale"
        )
        self._cube_xy_drift_kernel_width = _positive_float(
            self.config.cube_xy_drift_kernel_width, "cube_xy_drift_kernel_width"
        )

        raw_normal_force = np.asarray(self._core.normal_force_w_raw, dtype=np.float32)
        self.normal_force_w = np.zeros_like(raw_normal_force)
        self.contact_positions_w = np.asarray(
            self._core.contact_positions_w, dtype=np.float32
        ).copy()
        self._normal_force_samples = np.zeros(
            (CONTACT_FORCE_HISTORY_LENGTH,) + raw_normal_force.shape, dtype=np.float32
        )
        self._normal_force_sample_index = 0

        dof_count = self._position_lower.size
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

        self._default_joint_positions = np.asarray(
            self.hand.joint_positions, dtype=np.float32
        ).copy()
        self._zero_joint_velocities = np.zeros(dof_count, dtype=np.float32)
        self._default_cube_position = np.asarray(self.cube.position, dtype=np.float32).copy()
        self._default_cube_orientation = np.asarray(self.cube.orientation, dtype=np.float32).copy()
        self._zero_linear_velocity = np.zeros(3, dtype=np.float32)
        self._zero_angular_velocity = np.zeros(3, dtype=np.float32)
        self._accumulated_action = np.zeros(dof_count, dtype=np.float32)
        self._clear_contact_sensor()
        self._reset_episode()
        self._last_observation = self._observation()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._core.clear_transient_state()
        self.hand.set_joint_state(self._default_joint_positions, self._zero_joint_velocities)
        self.hand.set_joint_position_targets(self._default_joint_positions)
        self.cube.set_state(
            self._default_cube_position,
            self._default_cube_orientation,
            self._zero_linear_velocity,
            self._zero_angular_velocity,
        )
        self._accumulated_action.fill(0.0)
        self._clear_contact_sensor()
        self._reset_episode()
        self._last_observation = self._observation()
        return self._last_observation.copy(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action, targets = self._action_targets(action)
        self.hand.set_joint_position_targets(targets)
        status = _binding.StepStatus.OK
        for _ in range(self._decimation):
            status = self._core.step()
            if status != _binding.StepStatus.OK:
                self._clear_contact_sensor()
                break
            self._update_contact_sensor()
        self._episode_step += 1

        if status != _binding.StepStatus.OK:
            return self._failed_step()
        observation = self._observation()
        if not self.observation_space.contains(observation):
            return self._failed_step()

        lift_height = float(self.cube.position[2] - self._reset_cube_position[2])
        cube_xy_displacement = float(
            np.linalg.norm(self.cube.position[:2] - self._reset_cube_position[:2])
        )
        cube_xy_drift_penalty = self._cube_xy_drift_potential(cube_xy_displacement)
        is_success, failure_reason, terminated, truncated = self._termination(lift_height)
        reward = self._reward(
            action, lift_height, cube_xy_drift_penalty, is_success, failure_reason
        )
        if not np.isfinite(reward):
            return self._failed_step()

        self._lift_height = lift_height
        if failure_reason == "none":
            self._last_observation = observation.copy()
        info = self._info(
            is_success,
            failure_reason,
            lift_height,
            cube_xy_displacement,
            cube_xy_drift_penalty,
        )
        return observation, reward, terminated, truncated, info

    # Observations

    def _observation(self) -> np.ndarray:
        joint_positions = np.asarray(self.hand.joint_positions, dtype=np.float32)
        joint_velocities = np.asarray(self.hand.joint_velocities, dtype=np.float32)
        normalized_positions = np.clip(
            2.0 * (joint_positions - self._position_lower) / self._position_range - 1.0,
            -1.0,
            1.0,
        )
        normalized_velocities = np.clip(
            joint_velocities * self.config.joint_velocity_observation_scale, -1.0, 1.0
        )

        cube_position = np.asarray(self.cube.position, dtype=np.float32)
        cube_orientation = _unit_quaternion(self.cube.orientation)
        if cube_orientation[0] < 0.0:
            cube_orientation *= -1.0
        normalized_contact_forces = self._normalized_contact_forces()

        return np.ascontiguousarray(
            np.concatenate(
                (
                    normalized_positions,
                    normalized_velocities,
                    cube_position,
                    np.clip(cube_orientation, -1.0, 1.0),
                    self.cube.linear_velocity,
                    self.cube.angular_velocity,
                    normalized_contact_forces[0],
                    normalized_contact_forces[1],
                    self._accumulated_action,
                )
            ),
            dtype=np.float32,
        )

    def _normalized_contact_forces(self) -> np.ndarray:
        return np.clip(self.normal_force_w * self._contact_force_observation_scale, -1.0, 1.0)

    # Actions

    def _action_targets(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(f"action must have shape {self.action_space.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action must contain only finite values")
        action = np.ascontiguousarray(np.clip(action, -1.0, 1.0), dtype=np.float32)
        self._accumulated_action[:] = np.clip(
            self._accumulated_action + self.config.residual_action_coefficient * action,
            -1.0,
            1.0,
        )
        targets = np.ascontiguousarray(
            self._position_lower + 0.5 * (self._accumulated_action + 1.0) * self._position_range,
            dtype=np.float32,
        )
        return action, targets

    # Rewards

    def _reward(
        self,
        action: np.ndarray,
        lift_height: float,
        cube_xy_drift_penalty: float,
        is_success: bool,
        failure_reason: str,
    ) -> float:
        joint_velocities = np.asarray(self.hand.joint_velocities, dtype=np.float32)
        normalized_joint_velocities = np.clip(
            joint_velocities * self.config.joint_velocity_observation_scale, -1.0, 1.0
        )
        contact_pinch = self._contact_pinch_potential()
        lift = float(np.clip(lift_height / self.config.success_lift_height, 0.0, 1.0))
        state_reward = (
            self.config.reward_contact_pinch * contact_pinch + self.config.reward_lift_height * lift
        )
        regularization = (
            self.config.reward_residual_action_penalty * float(np.dot(action, action))
            + self.config.reward_joint_velocity_penalty
            * float(np.dot(normalized_joint_velocities, normalized_joint_velocities))
            + self.config.reward_cube_xy_drift_penalty * cube_xy_drift_penalty
            + self.config.reward_step_penalty
        )
        reward = (
            self.dt * (state_reward - regularization)
            + self.config.reward_success_bonus * float(is_success and self._terminate_on_success)
            - self.config.reward_failure_penalty * float(failure_reason != "none")
        )
        return float(reward)

    def _cube_xy_drift_potential(self, cube_xy_displacement: float) -> float:
        return float(np.tanh(cube_xy_displacement / self._cube_xy_drift_kernel_width))

    def _contact_pinch_potential(self) -> float:
        force_magnitudes = np.linalg.norm(self.normal_force_w, axis=1)
        if np.any(force_magnitudes <= np.finfo(np.float32).eps):
            return 0.0
        contact_activation = np.tanh(force_magnitudes / self._contact_force_reward_scale)
        force_opposition = np.clip(
            -np.dot(self.normal_force_w[0], self.normal_force_w[1])
            / (force_magnitudes[0] * force_magnitudes[1]),
            0.0,
            1.0,
        )
        return float(np.min(contact_activation) * force_opposition)

    # Terminations

    def _termination(self, lift_height: float) -> tuple[bool, str, bool, bool]:
        cube_position = np.asarray(self.cube.position, dtype=np.float32)
        failure_reason = self._failure_reason(cube_position)
        is_success = failure_reason == "none" and lift_height >= self.config.success_lift_height
        terminated = failure_reason != "none" or (is_success and self._terminate_on_success)
        truncated = not terminated and self._episode_step >= self.config.episode_length_steps
        return is_success, failure_reason, terminated, truncated

    def _failure_reason(self, cube_position: np.ndarray) -> str:
        displacement = float(np.linalg.norm(cube_position - self._reset_cube_position))
        if displacement > self.config.workspace_radius:
            return "workspace_escape"
        if cube_position[2] < self.config.minimum_cube_center_height:
            return "cube_below_minimum_height"
        return "none"

    # Miscellaneous

    def _clear_contact_sensor(self) -> None:
        self._normal_force_samples.fill(0.0)
        self._normal_force_sample_index = 0
        self.normal_force_w.fill(0.0)
        self.contact_positions_w.fill(np.nan)

    def _update_contact_sensor(self) -> None:
        self._normal_force_samples[self._normal_force_sample_index] = self._core.normal_force_w_raw
        self._normal_force_sample_index = (
            self._normal_force_sample_index + 1
        ) % CONTACT_FORCE_HISTORY_LENGTH
        self.normal_force_w[:] = np.mean(self._normal_force_samples, axis=0)
        self.contact_positions_w[:] = self._core.contact_positions_w

    def _reset_episode(self) -> None:
        self._episode_step = 0
        self._reset_cube_position = np.asarray(self.cube.position, dtype=np.float32).copy()
        self._lift_height = 0.0

    def _info(
        self,
        is_success: bool,
        failure_reason: str,
        lift_height: float,
        cube_xy_displacement: float,
        cube_xy_drift_penalty: float,
    ) -> dict:
        return {
            "is_success": is_success,
            "failure_reason": failure_reason,
            "lift_height": lift_height,
            "cube_xy_displacement": cube_xy_displacement,
            "cube_xy_drift_penalty": cube_xy_drift_penalty,
            "contact_pinch": self._contact_pinch_potential(),
            "step": self._episode_step,
        }

    def _failed_step(self) -> tuple[np.ndarray, float, bool, bool, dict]:
        info = {
            "is_success": False,
            "failure_reason": "non_finite_state",
            "lift_height": self._lift_height,
            "step": self._episode_step,
        }
        return (
            self._last_observation.copy(),
            -self.config.reward_failure_penalty,
            True,
            False,
            info,
        )
