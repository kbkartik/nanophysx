from __future__ import annotations

import copy
import platform
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import gymnasium as gym
import numpy as np

import _nano_pinch_lift as _binding


@dataclass(frozen=True)
class PinchLiftEnvConfig:
    position_action_scale_degrees: dict[str, float] = field(
        default_factory=lambda: {
            "index_mcp_abduction": 10.0,
            "index_mcp_flexion": 12.0,
            "index_pip_flexion": 14.0,
            "index_dip_flexion": 15.0,
            "thumb_cmc_opposition": 9.0,
            "thumb_cmc_flexion": 18.0,
            "thumb_mcp_flexion": 10.0,
            "thumb_ip_flexion": 25.0,
        }
    )
    episode_length_steps: int = 500
    approach_kernel_width: float = 0.01
    opposing_surface_tolerance: float = 0.002
    success_lift_height: float = 0.001
    success_dwell_steps: int = 10
    stable_lift_max_linear_speed: float = 0.10
    success_max_vertical_speed: float = 0.05
    success_max_angular_speed: float = 2.0
    workspace_radius: float = 0.15
    minimum_cube_center_height: float = 0.0
    drop_lift_height: float = 0.0005
    drop_grace_steps: int = 10
    observation_position_bound: float = 0.5
    observation_linear_velocity_bound: float = 20.0
    observation_angular_velocity_bound: float = 1000.0
    observation_tip_displacement_bound: float = 0.5
    reward_tip_approach: float = 1.0
    reward_pinch_contact: float = 2.0
    reward_lift_progress: float = 5.0
    reward_lifted: float = 2.0
    reward_stable_lift: float = 2.0
    reward_action_rate_penalty: float = 0.01
    reward_joint_velocity_penalty: float = 0.001
    reward_effort_penalty: float = 0.001
    reward_step_penalty: float = 0.25
    reward_success_bonus: float = 10.0
    reward_failure_penalty: float = 5.0
    reward_timeout_penalty: float = 5.0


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


def _package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class NanoPinchLiftEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": []}

    def __init__(self, config: PinchLiftEnvConfig | None = None) -> None:
        self.config = config or PinchLiftEnvConfig()
        self._validate_config()
        self._core = _binding.NanoPinchLiftCore()
        metadata = self._core.model_and_settings
        model = metadata["model"]
        simulation = metadata["simulation"]

        self._dof_count = int(model["dof_count"])
        self._dof_names = tuple(model["dof_names"])
        self._position_lower = self._model_vector(model, "position_lower")
        self._position_upper = self._model_vector(model, "position_upper")
        self._maximum_velocity = self._model_vector(model, "maximum_velocity")
        self._maximum_drive_effort = self._model_vector(model, "maximum_drive_effort")
        self._default_joint_positions = self._model_vector(model, "default_joint_positions")
        self._base_position = self._fixed_vector(model, "base_position", 3)
        self._base_orientation = self._unit_quaternion(model["base_orientation"])
        self._cube_half_extents = self._fixed_vector(model, "cube_half_extents", 3)
        self._physics_dt = float(simulation["physics_dt"])
        self._physics_substeps = int(simulation["environment_decimation"])
        self._environment_dt = float(simulation["environment_dt"])
        self._validate_model_and_settings(model)

        configured_dofs = set(self.config.position_action_scale_degrees)
        if configured_dofs != set(self._dof_names):
            raise ValueError("position action scales must match the C++ active DOF names")
        self._position_action_scale = np.deg2rad(
            [self.config.position_action_scale_degrees[name] for name in self._dof_names]
        ).astype(np.float32)
        if not np.all(np.isfinite(self._position_action_scale)) or np.any(
            self._position_action_scale <= 0.0
        ):
            raise ValueError("position action scales must be finite and positive")
        self._target_velocities = np.zeros(self._dof_count, dtype=np.float32)

        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._dof_count,),
            dtype=np.float32,
        )
        self._observation_layout = self._make_observation_layout()
        observation_size = self._observation_layout[-1]["stop"]
        observation_low = np.full(observation_size, -1.0, dtype=np.float32)
        observation_high = np.full(observation_size, 1.0, dtype=np.float32)
        raw_field_bounds = {
            "cube_position_base": self.config.observation_position_bound,
            "cube_linear_velocity_base": self.config.observation_linear_velocity_bound,
            "cube_angular_velocity_base": self.config.observation_angular_velocity_bound,
            "index_tip_displacement_base": self.config.observation_tip_displacement_bound,
            "thumb_tip_displacement_base": self.config.observation_tip_displacement_bound,
        }
        for field_name, bound in raw_field_bounds.items():
            field = next(item for item in self._observation_layout if item["name"] == field_name)
            observation_low[field["start"] : field["stop"]] = -bound
            observation_high[field["start"] : field["stop"]] = bound
        for field_name in (
            "normalized_joint_positions",
            "normalized_joint_velocities",
            "cube_orientation_base",
            "previous_action",
        ):
            field = next(item for item in self._observation_layout if item["name"] == field_name)
            observation_low[field["start"] : field["stop"]] = -1.0
            observation_high[field["start"] : field["stop"]] = 1.0
        self.observation_space = gym.spaces.Box(
            low=observation_low,
            high=observation_high,
            dtype=np.float32,
        )

        self._previous_action = np.zeros(self._dof_count, dtype=np.float32)
        self._resolved_targets = self._default_joint_positions.copy()
        self._episode_step = 0
        self._success_dwell_steps = 0
        self._drop_grace_steps = 0
        self._previous_valid_pinch = False
        self._previous_lifted = False
        self._ever_lifted = False
        self._reset_seed: int | None = None
        initial_state = self._core.read_physical_state()
        self._reset_cube_position = np.asarray(
            initial_state["cube_position"], dtype=np.float32
        ).copy()
        self._previous_lift_height = 0.0
        self._previous_lift_potential = 0.0
        self._previous_tip_approach_potential = self._tip_approach_potential(initial_state)
        self._last_observation = self._observation(initial_state)
        self._resolved_config = self._make_resolved_config(metadata)

    @property
    def resolved_config(self) -> dict[str, Any]:
        return copy.deepcopy(self._resolved_config)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options:
            raise ValueError("reset options are not supported")
        self._core.reset()
        self._previous_action.fill(0.0)
        self._resolved_targets[:] = self._default_joint_positions
        self._episode_step = 0
        self._success_dwell_steps = 0
        self._drop_grace_steps = 0
        self._previous_valid_pinch = False
        self._previous_lifted = False
        self._ever_lifted = False
        self._reset_seed = int(self.np_random_seed)
        state = self._core.read_physical_state()
        self._reset_cube_position = np.asarray(state["cube_position"], dtype=np.float32).copy()
        self._previous_lift_height = 0.0
        self._previous_lift_potential = 0.0
        self._previous_tip_approach_potential = self._tip_approach_potential(state)
        observation = self._observation(state)
        self._last_observation = observation.copy()
        return observation, {"reset_seed": self._reset_seed}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        previous_action = self._previous_action.copy()
        clipped_action, resolved_targets = self._resolve_action(action)
        self._core.control_step(resolved_targets, self._target_velocities)
        self._episode_step += 1
        self._previous_action[:] = clipped_action
        self._resolved_targets[:] = resolved_targets

        state = self._core.read_physical_state()
        step_result = self._core.read_step_result()
        invalid_state = not self._finite_step_data(state, step_result)
        engine_failure = int(step_result["failure_reason"])
        if engine_failure != 0:
            invalid_state = True

        if invalid_state:
            observation = self._last_observation.copy()
            joint_velocities = np.zeros(self._dof_count, dtype=np.float32)
            cube_position = self._reset_cube_position.copy()
            cube_linear_velocity = np.zeros(3, dtype=np.float32)
            cube_angular_velocity = np.zeros(3, dtype=np.float32)
            index_impulse = 0.0
            thumb_impulse = 0.0
            index_point = np.zeros(3, dtype=np.float32)
            thumb_point = np.zeros(3, dtype=np.float32)
            drive_impulses = np.zeros(self._dof_count, dtype=np.float32)
            mean_squared_effort = np.zeros(self._dof_count, dtype=np.float32)
            valid_pinch = False
            lift_height = self._previous_lift_height
            lift_progress = 0.0
            failure_reason = "non_finite_state"
        else:
            try:
                observation = self._observation(state)
            except (FloatingPointError, RuntimeError):
                invalid_state = True
                observation = self._last_observation.copy()
                failure_reason = "non_finite_state"
            else:
                if not self.observation_space.contains(observation):
                    invalid_state = True
                    observation = self._last_observation.copy()
                    failure_reason = "non_finite_state"
                else:
                    failure_reason = "none"
            joint_velocities = np.asarray(state["joint_velocities"], dtype=np.float32)
            cube_position = np.asarray(state["cube_position"], dtype=np.float32)
            cube_linear_velocity = np.asarray(state["cube_linear_velocity"], dtype=np.float32)
            cube_angular_velocity = np.asarray(state["cube_angular_velocity"], dtype=np.float32)
            index_impulse = float(step_result["index_normal_impulse"])
            thumb_impulse = float(step_result["thumb_normal_impulse"])
            index_point = np.asarray(
                step_result["index_contact_point_cube_local"], dtype=np.float32
            )
            thumb_point = np.asarray(
                step_result["thumb_contact_point_cube_local"], dtype=np.float32
            )
            drive_impulses = np.asarray(step_result["drive_impulses"], dtype=np.float32)
            mean_squared_effort = np.asarray(
                step_result["mean_squared_normalized_drive_effort"], dtype=np.float32
            )
            valid_pinch = bool(step_result["simultaneous_contact"]) and (
                index_impulse > 0.0
                and thumb_impulse > 0.0
                and self._point_in_opposing_region(index_point, -1.0)
                and self._point_in_opposing_region(thumb_point, 1.0)
            )
            lift_height = float(cube_position[2] - self._reset_cube_position[2])
            lift_progress = lift_height - self._previous_lift_height

        if lift_height >= self.config.success_lift_height:
            self._ever_lifted = True

        if not invalid_state:
            displacement = float(np.linalg.norm(cube_position - self._reset_cube_position))
            if displacement > self.config.workspace_radius:
                failure_reason = "workspace_escape"
            elif cube_position[2] < self.config.minimum_cube_center_height:
                failure_reason = "cube_below_minimum_height"
            else:
                on_ground_after_lift = (
                    self._ever_lifted
                    and lift_height <= self.config.drop_lift_height
                    and not valid_pinch
                )
                self._drop_grace_steps = self._drop_grace_steps + 1 if on_ground_after_lift else 0
                if self._drop_grace_steps >= self.config.drop_grace_steps:
                    failure_reason = "dropped_after_lift"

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
        previous_success_dwell_steps = self._success_dwell_steps
        self._success_dwell_steps = self._success_dwell_steps + 1 if success_step else 0
        is_success = self._success_dwell_steps >= self.config.success_dwell_steps
        terminated = is_success or failure_reason != "none"
        truncated = not terminated and self._episode_step >= self.config.episode_length_steps

        action_rate = clipped_action - previous_action
        normalized_joint_velocities = np.clip(joint_velocities / self._maximum_velocity, -1.0, 1.0)
        lift_potential = (
            float(
                np.clip(
                    lift_height / self.config.success_lift_height,
                    0.0,
                    1.0,
                )
            )
            if valid_pinch
            else 0.0
        )
        lifted = lift_height >= self.config.success_lift_height and valid_pinch
        tip_approach_potential = (
            self._tip_approach_potential(state)
            if self._finite_state_for_approach(state)
            else self._previous_tip_approach_potential
        )
        tip_approach_progress = tip_approach_potential - self._previous_tip_approach_potential
        pinch_contact_progress = float(valid_pinch) - float(self._previous_valid_pinch)
        lift_potential_progress = lift_potential - self._previous_lift_potential
        lifted_progress = float(lifted) - float(self._previous_lifted)
        stable_lift_progress = (
            self._success_dwell_steps - previous_success_dwell_steps
        ) / self.config.success_dwell_steps
        reward_terms = self._reward_terms(
            tip_approach_progress=tip_approach_progress,
            pinch_contact_progress=pinch_contact_progress,
            lift_potential_progress=lift_potential_progress,
            lifted_progress=lifted_progress,
            stable_lift_progress=stable_lift_progress,
            action_rate=action_rate,
            normalized_joint_velocities=normalized_joint_velocities,
            mean_squared_effort=mean_squared_effort,
            is_success=is_success,
            failed=failure_reason != "none",
            timed_out=truncated,
        )
        reward = float(reward_terms["total"]["weighted"])
        if not np.isfinite(reward):
            failure_reason = "non_finite_state"
            terminated = True
            truncated = False
            is_success = False
            reward_terms = self._failure_only_reward_terms()
            reward = float(reward_terms["total"]["weighted"])

        average_drive_effort = drive_impulses / self._environment_dt
        average_drive_power = np.abs(average_drive_effort * joint_velocities)
        physics_substeps = int(step_result["physics_substeps"])
        info: dict[str, Any] = {
            "is_success": is_success,
            "valid_pinch": valid_pinch,
            "failure_reason": failure_reason,
            "lift_height": lift_height,
            "lift_progress": lift_progress,
            "index_contact": index_impulse > 0.0,
            "thumb_contact": thumb_impulse > 0.0,
            "simultaneous_contact": bool(step_result["simultaneous_contact"]),
            "index_normal_impulse": index_impulse,
            "thumb_normal_impulse": thumb_impulse,
            "index_average_normal_force": index_impulse / self._environment_dt,
            "thumb_average_normal_force": thumb_impulse / self._environment_dt,
            "index_contact_point_cube_local": index_point.copy(),
            "thumb_contact_point_cube_local": thumb_point.copy(),
            "drive_impulses": drive_impulses.copy(),
            "average_drive_effort": average_drive_effort.astype(np.float32, copy=True),
            "mean_squared_normalized_drive_effort": mean_squared_effort.copy(),
            "average_drive_power": average_drive_power.astype(np.float32, copy=True),
            "action": clipped_action.copy(),
            "resolved_targets": resolved_targets.copy(),
            "action_norm": float(np.linalg.norm(clipped_action)),
            "action_rate_norm": float(np.linalg.norm(action_rate)),
            "resolved_target_norm": float(np.linalg.norm(resolved_targets)),
            "reward_terms": reward_terms,
            "control_step": self._episode_step,
            "physics_substeps": physics_substeps,
            "physics_substeps_total": (
                (self._episode_step - 1) * self._physics_substeps + physics_substeps
            ),
            "reset_seed": self._reset_seed,
        }

        self._previous_lift_height = lift_height
        self._previous_lift_potential = lift_potential
        self._previous_tip_approach_potential = tip_approach_potential
        self._previous_valid_pinch = valid_pinch
        self._previous_lifted = lifted
        if failure_reason == "none":
            self._last_observation = observation.copy()
        return observation, reward, terminated, truncated, info

    def render(self):
        return None

    def _read_visualization_state(self) -> dict[str, Any]:
        return self._core.read_visualization_state()

    def close(self) -> None:
        return None

    def _validate_config(self) -> None:
        positive_integer_fields = (
            "episode_length_steps",
            "success_dwell_steps",
            "drop_grace_steps",
        )
        for name in positive_integer_fields:
            value = getattr(self.config, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        positive_fields = (
            "approach_kernel_width",
            "success_lift_height",
            "stable_lift_max_linear_speed",
            "success_max_vertical_speed",
            "success_max_angular_speed",
            "workspace_radius",
            "observation_position_bound",
            "observation_linear_velocity_bound",
            "observation_angular_velocity_bound",
            "observation_tip_displacement_bound",
        )
        nonnegative_fields = (
            "opposing_surface_tolerance",
            "drop_lift_height",
            "reward_tip_approach",
            "reward_pinch_contact",
            "reward_lift_progress",
            "reward_lifted",
            "reward_stable_lift",
            "reward_action_rate_penalty",
            "reward_joint_velocity_penalty",
            "reward_effort_penalty",
            "reward_step_penalty",
            "reward_success_bonus",
            "reward_failure_penalty",
            "reward_timeout_penalty",
        )
        for name in positive_fields:
            value = float(getattr(self.config, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in nonnegative_fields:
            value = float(getattr(self.config, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.isfinite(self.config.minimum_cube_center_height):
            raise ValueError("minimum_cube_center_height must be finite")
        if self.config.drop_lift_height >= self.config.success_lift_height:
            raise ValueError("drop_lift_height must be below success_lift_height")

    def _validate_model_and_settings(self, model: dict[str, Any]) -> None:
        if self._dof_count <= 0 or len(self._dof_names) != self._dof_count:
            raise RuntimeError("C++ returned an invalid active-DOF description")
        if len(set(self._dof_names)) != self._dof_count:
            raise RuntimeError("C++ active DOF names must be unique")
        if np.any(self._position_upper <= self._position_lower):
            raise RuntimeError("C++ joint position limits must have positive range")
        if np.any(self._maximum_velocity <= 0.0) or np.any(self._maximum_drive_effort <= 0.0):
            raise RuntimeError("C++ velocity and drive-effort limits must be positive")
        if not np.all(np.asarray(model["position_limit_enabled"], dtype=np.bool_)):
            raise RuntimeError("every active C++ DOF must have its position limit enabled")
        if not np.all(np.asarray(model["motor_enabled"], dtype=np.bool_)):
            raise RuntimeError("every active C++ DOF must have its motor enabled")
        if np.any(self._cube_half_extents <= 0.0):
            raise RuntimeError("C++ cube half-extents must be positive")
        if self._physics_dt <= 0.0 or self._physics_substeps <= 0:
            raise RuntimeError("C++ physics timestep and decimation must be positive")
        expected_environment_dt = self._physics_dt * self._physics_substeps
        if not np.isclose(self._environment_dt, expected_environment_dt):
            raise RuntimeError("C++ environment_dt must equal physics_dt times decimation")

    def _model_vector(self, model: dict[str, Any], name: str) -> np.ndarray:
        return self._fixed_vector(model, name, self._dof_count)

    @staticmethod
    def _fixed_vector(model: dict[str, Any], name: str, size: int) -> np.ndarray:
        value = np.ascontiguousarray(model[name], dtype=np.float32)
        if value.shape != (size,) or not np.all(np.isfinite(value)):
            raise RuntimeError(f"C++ {name} must be a finite float32 vector of size {size}")
        return value

    @staticmethod
    def _unit_quaternion(value: Any) -> np.ndarray:
        quaternion = np.ascontiguousarray(value, dtype=np.float32)
        if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
            raise RuntimeError("C++ orientation must be a finite float32 quaternion")
        norm = float(np.linalg.norm(quaternion))
        if norm <= np.finfo(np.float32).eps:
            raise RuntimeError("C++ orientation must have non-zero norm")
        return quaternion / norm

    def _make_observation_layout(self) -> tuple[dict[str, int | str], ...]:
        fields = (
            ("normalized_joint_positions", self._dof_count),
            ("normalized_joint_velocities", self._dof_count),
            ("cube_position_base", 3),
            ("cube_orientation_base", 4),
            ("cube_linear_velocity_base", 3),
            ("cube_angular_velocity_base", 3),
            ("index_tip_displacement_base", 3),
            ("thumb_tip_displacement_base", 3),
            ("previous_action", self._dof_count),
        )
        layout: list[dict[str, int | str]] = []
        start = 0
        for name, size in fields:
            layout.append({"name": name, "start": start, "stop": start + size})
            start += size
        return tuple(layout)

    def _make_resolved_config(self, metadata: dict[str, Any]) -> dict[str, Any]:
        task = asdict(self.config)
        task["position_action_scale_radians"] = self._position_action_scale.tolist()
        task["environment_dt"] = self._environment_dt
        task["physics_dt"] = self._physics_dt
        task["physics_substeps"] = self._physics_substeps
        return _to_builtin(
            {
                "task": task,
                "model": metadata["model"],
                "simulation": metadata["simulation"],
                "observation": {
                    "dtype": "float32",
                    "size": self.observation_space.shape[0],
                    "layout": self._observation_layout,
                    "low": self.observation_space.low,
                    "high": self.observation_space.high,
                },
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "gymnasium": gym.__version__,
                    "pybind11": _binding.pybind11_version,
                    "nanosim_pinch_lift": _binding.__version__,
                    "torch": _package_version("torch"),
                    "tensorboard": _package_version("tensorboard"),
                    "tyro": _package_version("tyro"),
                },
            }
        )

    def _resolve_action(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        normalized_action = np.asarray(action, dtype=np.float32)
        if normalized_action.shape != self.action_space.shape:
            raise ValueError(f"action must have shape {self.action_space.shape}")
        if not np.all(np.isfinite(normalized_action)):
            raise ValueError("action must contain only finite values")
        normalized_action = np.ascontiguousarray(
            np.clip(normalized_action, self.action_space.low, self.action_space.high),
            dtype=np.float32,
        )
        targets = np.ascontiguousarray(
            np.clip(
                self._default_joint_positions + self._position_action_scale * normalized_action,
                self._position_lower,
                self._position_upper,
            ),
            dtype=np.float32,
        )
        return normalized_action, targets

    def _observation(self, state: dict[str, Any]) -> np.ndarray:
        joint_positions = np.asarray(state["joint_positions"], dtype=np.float32)
        joint_velocities = np.asarray(state["joint_velocities"], dtype=np.float32)
        normalized_positions = np.clip(
            2.0
            * (joint_positions - self._position_lower)
            / (self._position_upper - self._position_lower)
            - 1.0,
            -1.0,
            1.0,
        )
        normalized_velocities = np.clip(
            joint_velocities / self._maximum_velocity,
            -1.0,
            1.0,
        )

        world_to_base = _quat_conjugate(self._base_orientation)
        cube_position_world = np.asarray(state["cube_position"], dtype=np.float32)
        cube_orientation_world = self._unit_quaternion(state["cube_orientation"])
        cube_position = _quat_rotate(world_to_base, cube_position_world - self._base_position)
        cube_orientation = _quat_multiply(world_to_base, cube_orientation_world)
        cube_orientation /= np.linalg.norm(cube_orientation)
        if cube_orientation[0] < 0.0:
            cube_orientation *= -1.0
        cube_orientation = np.clip(cube_orientation, -1.0, 1.0)

        cube_linear_velocity = _quat_rotate(
            world_to_base,
            np.asarray(state["cube_linear_velocity"], dtype=np.float32),
        )
        cube_angular_velocity = _quat_rotate(
            world_to_base,
            np.asarray(state["cube_angular_velocity"], dtype=np.float32),
        )
        index_displacement = _quat_rotate(
            world_to_base,
            np.asarray(state["index_tip_position"], dtype=np.float32) - cube_position_world,
        )
        thumb_displacement = _quat_rotate(
            world_to_base,
            np.asarray(state["thumb_tip_position"], dtype=np.float32) - cube_position_world,
        )
        observation = np.ascontiguousarray(
            np.concatenate(
                (
                    normalized_positions,
                    normalized_velocities,
                    cube_position,
                    cube_orientation,
                    cube_linear_velocity,
                    cube_angular_velocity,
                    index_displacement,
                    thumb_displacement,
                    self._previous_action,
                )
            ),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(observation)):
            raise FloatingPointError("C++ produced a non-finite policy observation")
        return observation

    def _point_in_opposing_region(self, point: np.ndarray, side: float) -> bool:
        tolerance = self.config.opposing_surface_tolerance
        return bool(
            abs(float(point[0]) - side * float(self._cube_half_extents[0])) <= tolerance
            and abs(float(point[1])) <= float(self._cube_half_extents[1]) + tolerance
            and abs(float(point[2])) <= float(self._cube_half_extents[2]) + tolerance
        )

    def _tip_surface_distance(self, state: dict[str, Any], tip_key: str, side: float) -> float:
        cube_position = np.asarray(state["cube_position"], dtype=np.float32)
        cube_orientation = self._unit_quaternion(state["cube_orientation"])
        tip_position = np.asarray(state[tip_key], dtype=np.float32)
        tip_cube_local = _quat_rotate(
            _quat_conjugate(cube_orientation), tip_position - cube_position
        )
        closest_surface_point = np.asarray(
            [
                side * self._cube_half_extents[0],
                np.clip(
                    tip_cube_local[1],
                    -self._cube_half_extents[1],
                    self._cube_half_extents[1],
                ),
                np.clip(
                    tip_cube_local[2],
                    -self._cube_half_extents[2],
                    self._cube_half_extents[2],
                ),
            ],
            dtype=np.float32,
        )
        return float(np.linalg.norm(tip_cube_local - closest_surface_point))

    def _tip_approach_potential(self, state: dict[str, Any]) -> float:
        index_distance = self._tip_surface_distance(state, "index_tip_position", -1.0)
        thumb_distance = self._tip_surface_distance(state, "thumb_tip_position", 1.0)
        return float(
            2.0
            - np.tanh(index_distance / self.config.approach_kernel_width)
            - np.tanh(thumb_distance / self.config.approach_kernel_width)
        )

    def _reward_terms(
        self,
        *,
        tip_approach_progress: float,
        pinch_contact_progress: float,
        lift_potential_progress: float,
        lifted_progress: float,
        stable_lift_progress: float,
        action_rate: np.ndarray,
        normalized_joint_velocities: np.ndarray,
        mean_squared_effort: np.ndarray,
        is_success: bool,
        failed: bool,
        timed_out: bool,
    ) -> dict[str, dict[str, float]]:
        raw_terms = {
            "tip_approach": tip_approach_progress / self._environment_dt,
            "pinch_contact": pinch_contact_progress / self._environment_dt,
            "lift_progress": lift_potential_progress / self._environment_dt,
            "lifted": lifted_progress / self._environment_dt,
            "stable_lift": stable_lift_progress / self._environment_dt,
            "action_rate_penalty": -float(np.dot(action_rate, action_rate)),
            "joint_velocity_penalty": -float(
                np.dot(normalized_joint_velocities, normalized_joint_velocities)
            ),
            "effort_penalty": -float(np.sum(mean_squared_effort)),
            "step_penalty": -1.0,
            "success_bonus": float(is_success),
            "failure_penalty": -float(failed),
            "timeout_penalty": -float(timed_out),
        }
        weights = {
            "tip_approach": self.config.reward_tip_approach,
            "pinch_contact": self.config.reward_pinch_contact,
            "lift_progress": self.config.reward_lift_progress,
            "lifted": self.config.reward_lifted,
            "stable_lift": self.config.reward_stable_lift,
            "action_rate_penalty": self.config.reward_action_rate_penalty,
            "joint_velocity_penalty": self.config.reward_joint_velocity_penalty,
            "effort_penalty": self.config.reward_effort_penalty,
            "step_penalty": self.config.reward_step_penalty,
            "success_bonus": self.config.reward_success_bonus,
            "failure_penalty": self.config.reward_failure_penalty,
            "timeout_penalty": self.config.reward_timeout_penalty,
        }
        terminal_terms = {"success_bonus", "failure_penalty", "timeout_penalty"}
        terms: dict[str, dict[str, float]] = {}
        total_raw = 0.0
        total_weighted = 0.0
        for name, raw in raw_terms.items():
            scale = 1.0 if name in terminal_terms else self._environment_dt
            weighted = raw * weights[name] * scale
            terms[name] = {"raw": raw, "weighted": weighted}
            total_raw += raw
            total_weighted += weighted
        terms["total"] = {"raw": total_raw, "weighted": total_weighted}
        return terms

    def _failure_only_reward_terms(self) -> dict[str, dict[str, float]]:
        names = (
            "tip_approach",
            "pinch_contact",
            "lift_progress",
            "lifted",
            "stable_lift",
            "action_rate_penalty",
            "joint_velocity_penalty",
            "effort_penalty",
            "step_penalty",
            "success_bonus",
            "timeout_penalty",
        )
        terms = {name: {"raw": 0.0, "weighted": 0.0} for name in names}
        weighted = -self.config.reward_failure_penalty
        terms["failure_penalty"] = {"raw": -1.0, "weighted": weighted}
        terms["total"] = {"raw": -1.0, "weighted": weighted}
        return terms

    def _finite_step_data(self, state: dict[str, Any], step_result: dict[str, Any]) -> bool:
        state_fields = (
            "joint_positions",
            "joint_velocities",
            "cube_position",
            "cube_orientation",
            "cube_linear_velocity",
            "cube_angular_velocity",
            "index_tip_position",
            "thumb_tip_position",
        )
        result_fields = (
            "index_normal_impulse",
            "index_contact_point_cube_local",
            "thumb_normal_impulse",
            "thumb_contact_point_cube_local",
            "drive_impulses",
            "mean_squared_normalized_drive_effort",
        )
        return all(np.all(np.isfinite(np.asarray(state[name]))) for name in state_fields) and all(
            np.all(np.isfinite(np.asarray(step_result[name]))) for name in result_fields
        )

    @staticmethod
    def _finite_state_for_approach(state: dict[str, Any]) -> bool:
        finite = all(
            np.all(np.isfinite(np.asarray(state[name])))
            for name in (
                "cube_position",
                "cube_orientation",
                "index_tip_position",
                "thumb_tip_position",
            )
        )
        if not finite:
            return False
        cube_orientation = np.asarray(state["cube_orientation"])
        return float(np.linalg.norm(cube_orientation)) > np.finfo(np.float32).eps
