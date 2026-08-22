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

        self.dof_names = tuple(_binding.hand_dof_names)
        self._position_lower = np.asarray(self.hand.position_lower, dtype=np.float32)
        self._position_upper = np.asarray(self.hand.position_upper, dtype=np.float32)
        self._position_range = self._position_upper - self._position_lower
        self._index_tip_local_point = np.asarray(
            self.config.index_tip_local_point, dtype=np.float32
        )
        self._thumb_tip_local_point = np.asarray(
            self.config.thumb_tip_local_point, dtype=np.float32
        )
        self.physics_dt = float(self._core.physics_dt)
        self.dt = self.physics_dt * self.config.decimation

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

        self._default_joint_positions = np.asarray(
            self.hand.joint_positions, dtype=np.float32
        ).copy()
        self._zero_joint_velocities = np.zeros(dof_count, dtype=np.float32)
        self._default_cube_position = np.asarray(self.cube.position, dtype=np.float32).copy()
        self._default_cube_orientation = np.asarray(self.cube.orientation, dtype=np.float32).copy()
        self._zero_linear_velocity = np.zeros(3, dtype=np.float32)
        self._zero_angular_velocity = np.zeros(3, dtype=np.float32)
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
        self._reset_episode()
        self._last_observation = self._observation()
        return self._last_observation.copy(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action, targets = self._action_targets(action)
        self.hand.set_joint_position_targets(targets)
        status = self._core.step(self.config.decimation)
        self._episode_step += 1

        if status != _binding.StepStatus.OK:
            return self._failed_step()
        observation = self._observation()
        if not self.observation_space.contains(observation):
            return self._failed_step()

        lift_height = float(self.cube.position[2] - self._reset_cube_position[2])
        is_success, failure_reason, terminated, truncated = self._termination(lift_height)
        reward = self._reward(action, lift_height, is_success, failure_reason)
        if not np.isfinite(reward):
            return self._failed_step()

        self._lift_height = lift_height
        if failure_reason == "none":
            self._last_observation = observation.copy()
        info = self._info(is_success, failure_reason, lift_height)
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
        index_tip, thumb_tip = self._tip_displacements(cube_position)

        return np.ascontiguousarray(
            np.concatenate(
                (
                    normalized_positions,
                    normalized_velocities,
                    cube_position,
                    np.clip(cube_orientation, -1.0, 1.0),
                    self.cube.linear_velocity,
                    self.cube.angular_velocity,
                    index_tip,
                    thumb_tip,
                    self._accumulated_action,
                )
            ),
            dtype=np.float32,
        )

    def _tip_displacements(
        self, cube_position: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        cube_position = (
            np.asarray(self.cube.position, dtype=np.float32)
            if cube_position is None
            else cube_position
        )
        index_tip = self.hand.link_point_world(
            self.config.index_tip_link_id, self._index_tip_local_point
        )
        thumb_tip = self.hand.link_point_world(
            self.config.thumb_tip_link_id, self._thumb_tip_local_point
        )
        return index_tip - cube_position, thumb_tip - cube_position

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
        is_success: bool,
        failure_reason: str,
    ) -> float:
        joint_velocities = np.asarray(self.hand.joint_velocities, dtype=np.float32)
        normalized_joint_velocities = np.clip(
            joint_velocities * self.config.joint_velocity_observation_scale, -1.0, 1.0
        )
        index_tip, thumb_tip = self._tip_displacements()
        tip_approach = self._tip_approach_potential(index_tip, thumb_tip)
        lift = float(np.clip(lift_height / self.config.success_lift_height, 0.0, 1.0))
        state_reward = (
            self.config.reward_tip_approach * tip_approach + self.config.reward_lift_height * lift
        )
        regularization = (
            self.config.reward_residual_action_penalty * float(np.dot(action, action))
            + self.config.reward_joint_velocity_penalty
            * float(np.dot(normalized_joint_velocities, normalized_joint_velocities))
            + self.config.reward_step_penalty
        )
        reward = (
            self.dt * (state_reward - regularization)
            + self.config.reward_success_bonus * float(is_success)
            - self.config.reward_failure_penalty * float(failure_reason != "none")
        )
        return float(reward)

    def _tip_approach_potential(self, index_tip: np.ndarray, thumb_tip: np.ndarray) -> float:
        return float(
            2.0
            - np.tanh(np.linalg.norm(index_tip) / self.config.approach_kernel_width)
            - np.tanh(np.linalg.norm(thumb_tip) / self.config.approach_kernel_width)
        )

    # Terminations

    def _termination(self, lift_height: float) -> tuple[bool, str, bool, bool]:
        cube_position = np.asarray(self.cube.position, dtype=np.float32)
        failure_reason = self._failure_reason(cube_position)
        is_success = failure_reason == "none" and lift_height >= self.config.success_lift_height
        terminated = is_success or failure_reason != "none"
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

    def _reset_episode(self) -> None:
        self._episode_step = 0
        self._reset_cube_position = np.asarray(self.cube.position, dtype=np.float32).copy()
        self._lift_height = 0.0

    def _info(self, is_success: bool, failure_reason: str, lift_height: float) -> dict:
        return {
            "is_success": is_success,
            "failure_reason": failure_reason,
            "lift_height": lift_height,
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
