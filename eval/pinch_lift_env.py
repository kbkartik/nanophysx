from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import _nano_pinch_lift as _binding
import gymnasium as gym
import numpy as np
import yaml


def load_rl_config(path: Path | None = None) -> dict:
    path = path or Path(__file__).with_name("rl_config.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _quat_conjugate(quaternion: np.ndarray) -> np.ndarray:
    result = quaternion.copy()
    result[1:] *= -1.0
    return result


def _quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float32,
    )


def _quat_rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    quaternion_vector = quaternion[1:]
    twice_cross = 2.0 * np.cross(quaternion_vector, vector)
    return vector + quaternion[0] * twice_cross + np.cross(quaternion_vector, twice_cross)


def _unit_quaternion(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    return quaternion / np.linalg.norm(quaternion)


class NanoPinchLiftEnv(gym.Env[np.ndarray, np.ndarray]):
    """Pinch a cube between two fingers and lift it from the ground."""

    metadata: ClassVar = {"render_modes": []}

    def __init__(self, config: dict | None = None) -> None:
        values = load_rl_config()["environment"] if config is None else config
        self.config = SimpleNamespace(**values)
        self._core = _binding.NanoPinchLiftCore()
        self.hand = self._core.hand
        self.cube = self._core.cube
        self.result = self._core.result

        self.dof_names = tuple(self.hand.dof_names)
        self._position_lower = np.asarray(self.hand.position_lower, dtype=np.float32)
        self._position_upper = np.asarray(self.hand.position_upper, dtype=np.float32)
        self._position_range = self._position_upper - self._position_lower
        self._maximum_velocity = np.asarray(self.hand.maximum_velocity, dtype=np.float32)
        self._base_position = np.asarray(self.hand.base_position, dtype=np.float32)
        self._base_orientation = _unit_quaternion(self.hand.base_orientation)
        self._cube_half_extents = np.asarray(self.cube.half_extents, dtype=np.float32)
        self.dt = float(self._core.dt)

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
                np.full(3, self.config.observation_tip_displacement_bound),
                np.full(3, self.config.observation_tip_displacement_bound),
                np.ones(dof_count),
            )
        ).astype(np.float32)
        self.observation_space = gym.spaces.Box(
            -observation_bounds, observation_bounds, dtype=np.float32
        )

        self._target_velocities = np.zeros(dof_count, dtype=np.float32)
        self._previous_action = np.zeros(dof_count, dtype=np.float32)
        self._accumulated_action = np.zeros(dof_count, dtype=np.float32)
        self._reset_episode()
        self._last_observation = self._observation()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._core.reset()
        self._previous_action.fill(0.0)
        self._accumulated_action.fill(0.0)
        self._reset_episode()
        self._last_observation = self._observation()
        return self._last_observation.copy(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        previous_action = self._previous_action.copy()
        action, targets = self._action_targets(action)
        self._core.control_step(targets, self._target_velocities)
        self._episode_step += 1
        self._previous_action[:] = action

        if self.result.failed:
            return self._failed_step()
        observation = self._observation()
        if not self.observation_space.contains(observation):
            return self._failed_step()

        valid_pinch = self._valid_pinch()
        lift_height = float(self.cube.position[2] - self._reset_cube_position[2])
        previous_success_dwell = self._success_dwell
        is_success, failure_reason, terminated, truncated = self._termination(
            valid_pinch, lift_height
        )
        reward = self._reward(
            action,
            previous_action,
            valid_pinch,
            lift_height,
            is_success,
            failure_reason,
            truncated,
            previous_success_dwell,
        )
        if not np.isfinite(reward):
            return self._failed_step()

        self._lift_height = lift_height
        if failure_reason == "none":
            self._last_observation = observation.copy()
        info = self._info(is_success, valid_pinch, failure_reason, lift_height)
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
        normalized_velocities = np.clip(joint_velocities / self._maximum_velocity, -1.0, 1.0)

        world_to_base = _quat_conjugate(self._base_orientation)
        cube_position_world = np.asarray(self.cube.position, dtype=np.float32)
        cube_orientation_world = _unit_quaternion(self.cube.orientation)
        cube_position = _quat_rotate(world_to_base, cube_position_world - self._base_position)
        cube_orientation = _quat_multiply(world_to_base, cube_orientation_world)
        cube_orientation /= np.linalg.norm(cube_orientation)
        if cube_orientation[0] < 0.0:
            cube_orientation *= -1.0

        return np.ascontiguousarray(
            np.concatenate(
                (
                    normalized_positions,
                    normalized_velocities,
                    cube_position,
                    np.clip(cube_orientation, -1.0, 1.0),
                    _quat_rotate(world_to_base, self.cube.linear_velocity),
                    _quat_rotate(world_to_base, self.cube.angular_velocity),
                    _quat_rotate(
                        world_to_base,
                        self.hand.index_tip_position - cube_position_world,
                    ),
                    _quat_rotate(
                        world_to_base,
                        self.hand.thumb_tip_position - cube_position_world,
                    ),
                    self._accumulated_action,
                )
            ),
            dtype=np.float32,
        )

    def _tip_positions_in_cube(self) -> tuple[np.ndarray, np.ndarray]:
        cube_position = np.asarray(self.cube.position, dtype=np.float32)
        world_to_cube = _quat_conjugate(_unit_quaternion(self.cube.orientation))
        index_tip = _quat_rotate(world_to_cube, self.hand.index_tip_position - cube_position)
        thumb_tip = _quat_rotate(world_to_cube, self.hand.thumb_tip_position - cube_position)
        return index_tip, thumb_tip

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
        previous_action: np.ndarray,
        valid_pinch: bool,
        lift_height: float,
        is_success: bool,
        failure_reason: str,
        truncated: bool,
        previous_success_dwell: int,
    ) -> float:
        joint_velocities = np.asarray(self.hand.joint_velocities, dtype=np.float32)
        index_tip, thumb_tip = self._tip_positions_in_cube()
        tip_approach = self._tip_approach_potential(index_tip, thumb_tip)
        lift_potential = (
            float(np.clip(lift_height / self.config.success_lift_height, 0.0, 1.0))
            if valid_pinch
            else 0.0
        )
        lifted = lift_height >= self.config.success_lift_height and valid_pinch
        normalized_joint_velocities = np.clip(joint_velocities / self._maximum_velocity, -1.0, 1.0)
        effort = np.asarray(self.result.mean_squared_normalized_drive_effort, dtype=np.float32)

        progress_reward = (
            self.config.reward_tip_approach * (tip_approach - self._previous_tip_approach)
            + self.config.reward_pinch_contact
            * (float(valid_pinch) - float(self._previous_valid_pinch))
            + self.config.reward_lift_progress * (lift_potential - self._previous_lift_potential)
            + self.config.reward_lifted * (float(lifted) - float(self._previous_lifted))
            + self.config.reward_stable_lift
            * (self._success_dwell - previous_success_dwell)
            / self.config.success_dwell_steps
        )
        action_rate = action - previous_action
        regularization = (
            self.config.reward_action_rate_penalty * float(np.dot(action_rate, action_rate))
            + self.config.reward_joint_velocity_penalty
            * float(np.dot(normalized_joint_velocities, normalized_joint_velocities))
            + self.config.reward_effort_penalty * float(np.sum(effort))
            + self.config.reward_step_penalty
        )
        reward = (
            progress_reward
            - self.dt * regularization
            + self.config.reward_success_bonus * float(is_success)
            - self.config.reward_failure_penalty * float(failure_reason != "none")
            - self.config.reward_timeout_penalty * float(truncated)
        )

        self._previous_tip_approach = tip_approach
        self._previous_valid_pinch = valid_pinch
        self._previous_lift_potential = lift_potential
        self._previous_lifted = lifted
        return float(reward)

    def _tip_approach_potential(self, index_tip: np.ndarray, thumb_tip: np.ndarray) -> float:
        index_distance = self._tip_surface_distance(index_tip, -1.0)
        thumb_distance = self._tip_surface_distance(thumb_tip, 1.0)
        return float(
            2.0
            - np.tanh(index_distance / self.config.approach_kernel_width)
            - np.tanh(thumb_distance / self.config.approach_kernel_width)
        )

    def _tip_surface_distance(self, tip: np.ndarray, side: float) -> float:
        closest_surface_point = np.asarray(
            [
                side * self._cube_half_extents[0],
                np.clip(tip[1], -self._cube_half_extents[1], self._cube_half_extents[1]),
                np.clip(tip[2], -self._cube_half_extents[2], self._cube_half_extents[2]),
            ],
            dtype=np.float32,
        )
        return float(np.linalg.norm(tip - closest_surface_point))

    # Terminations

    def _termination(self, valid_pinch: bool, lift_height: float) -> tuple[bool, str, bool, bool]:
        cube_position = np.asarray(self.cube.position, dtype=np.float32)
        cube_linear_velocity = np.asarray(self.cube.linear_velocity, dtype=np.float32)
        cube_angular_velocity = np.asarray(self.cube.angular_velocity, dtype=np.float32)
        if lift_height >= self.config.success_lift_height:
            self._ever_lifted = True
        failure_reason = self._failure_reason(cube_position, lift_height, valid_pinch)

        stable_lift = (
            lift_height >= self.config.success_lift_height
            and valid_pinch
            and float(np.linalg.norm(cube_linear_velocity))
            <= self.config.stable_lift_max_linear_speed
            and float(np.linalg.norm(cube_angular_velocity))
            <= self.config.success_max_angular_speed
        )
        success_step = (
            failure_reason == "none"
            and stable_lift
            and abs(float(cube_linear_velocity[2])) <= self.config.success_max_vertical_speed
        )
        self._success_dwell = self._success_dwell + 1 if success_step else 0
        is_success = self._success_dwell >= self.config.success_dwell_steps
        terminated = is_success or failure_reason != "none"
        truncated = not terminated and self._episode_step >= self.config.episode_length_steps
        return is_success, failure_reason, terminated, truncated

    def _failure_reason(
        self, cube_position: np.ndarray, lift_height: float, valid_pinch: bool
    ) -> str:
        displacement = float(np.linalg.norm(cube_position - self._reset_cube_position))
        if displacement > self.config.workspace_radius:
            return "workspace_escape"
        if cube_position[2] < self.config.minimum_cube_center_height:
            return "cube_below_minimum_height"

        dropped = (
            self._ever_lifted and lift_height <= self.config.drop_lift_height and not valid_pinch
        )
        self._drop_grace = self._drop_grace + 1 if dropped else 0
        if self._drop_grace >= self.config.drop_grace_steps:
            return "dropped_after_lift"
        return "none"

    def _valid_pinch(self) -> bool:
        return bool(
            self.result.simultaneous_contact
            and self.result.index_normal_impulse > 0.0
            and self.result.thumb_normal_impulse > 0.0
            and self._opposing_contact(self.result.index_contact_point_cube_local, -1.0)
            and self._opposing_contact(self.result.thumb_contact_point_cube_local, 1.0)
        )

    def _opposing_contact(self, point: np.ndarray, side: float) -> bool:
        tolerance = self.config.opposing_surface_tolerance
        return bool(
            abs(float(point[0]) - side * float(self._cube_half_extents[0])) <= tolerance
            and abs(float(point[1])) <= float(self._cube_half_extents[1]) + tolerance
            and abs(float(point[2])) <= float(self._cube_half_extents[2]) + tolerance
        )

    # Miscellaneous

    def _reset_episode(self) -> None:
        self._episode_step = 0
        self._success_dwell = 0
        self._drop_grace = 0
        self._previous_valid_pinch = False
        self._previous_lifted = False
        self._ever_lifted = False
        self._reset_cube_position = np.asarray(self.cube.position, dtype=np.float32).copy()
        self._lift_height = 0.0
        self._previous_lift_potential = 0.0
        index_tip, thumb_tip = self._tip_positions_in_cube()
        self._previous_tip_approach = self._tip_approach_potential(index_tip, thumb_tip)

    def _info(
        self, is_success: bool, valid_pinch: bool, failure_reason: str, lift_height: float
    ) -> dict:
        return {
            "is_success": is_success,
            "valid_pinch": valid_pinch,
            "failure_reason": failure_reason,
            "lift_height": lift_height,
            "index_contact": self.result.index_normal_impulse > 0.0,
            "thumb_contact": self.result.thumb_normal_impulse > 0.0,
            "step": self._episode_step,
        }

    def _failed_step(self) -> tuple[np.ndarray, float, bool, bool, dict]:
        info = {
            "is_success": False,
            "valid_pinch": False,
            "failure_reason": "non_finite_state",
            "lift_height": self._lift_height,
            "index_contact": False,
            "thumb_contact": False,
            "step": self._episode_step,
        }
        return (
            self._last_observation.copy(),
            -self.config.reward_failure_penalty,
            True,
            False,
            info,
        )
