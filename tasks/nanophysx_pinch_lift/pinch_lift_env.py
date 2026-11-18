"""Pinch and lift MDP: actions, observations, rewards, and episode transitions."""

from pathlib import Path

import gymnasium as gym
import numpy as np

import sim
from sim.mjcf import load_mjcf
from sim.model import parse_simulation


def relative_quaternion(q, reference):
    """Return the relative quaternion with a nonnegative scalar component."""
    q = np.asarray(q, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    scalar = np.sum(q * reference, axis=-1)
    vector = (
        reference[..., :1] * q[..., 1:]
        - q[..., :1] * reference[..., 1:]
        - np.cross(reference[..., 1:], q[..., 1:])
    )
    vector *= np.where(scalar >= 0.0, np.float32(1.0), np.float32(-1.0))[..., None]
    return abs(scalar), vector


def orientation_error(q, reference):
    """Return total angular error in radians, including rotation about every axis."""
    q = np.asarray(q, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    reference_norm = np.linalg.norm(reference)
    scalar, vector = relative_quaternion(q / q_norm, reference / reference_norm)
    return 2.0 * np.arctan2(np.linalg.norm(vector), scalar)


class NanoPinchLiftEnv(gym.Env):
    """Pinch, lift, and hold, checked after each decimation block."""

    def __init__(self, config):
        self.config = config
        self.orientation_failure_degrees = float(
            config["termination"]["orientation_failure_degrees"]
        )
        if (
            not np.isfinite(self.orientation_failure_degrees)
            or self.orientation_failure_degrees <= 0.0
        ):
            raise ValueError("Orientation failure angle must be finite and positive")
        scene_path = Path(__file__).resolve().parents[1] / "pinch_lift_models" / "pinch_lift.xml"
        inputs, physical_link_ids, _ = parse_simulation(
            load_mjcf(scene_path), config["environment"]
        )
        self.sim = sim.Simulation(inputs)
        self.initial_state = inputs["initial_state"]
        self.hand_physical_link_ids = tuple(physical_link_ids.values())
        self.contact_sensor_link_ids = [
            physical_link_ids[name] for name in config["environment"]["contact_sensor_link_names"]
        ]
        sensor_count = len(self.contact_sensor_link_ids)
        # The sensor API requires a position buffer, but the task reads forces and wrenches.
        self.contact_positions_w = np.empty((sensor_count, 0, 3), dtype=np.float32)
        history = config["observation"]["sensor_history_steps"]
        self.normal_force_samples_w = np.zeros((history, sensor_count, 3), dtype=np.float32)
        self.joint_wrench_samples_w = np.zeros((history, sensor_count, 6), dtype=np.float32)
        self.joint_lower = self.sim.joint_position_lower
        self.joint_span = self.sim.joint_position_upper - self.joint_lower
        dof_count = len(self.joint_lower)
        self.accumulated_action = np.zeros(dof_count, dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (dof_count,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, (3 * dof_count + 19 + 6 * sensor_count,), dtype=np.float32
        )
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(self.initial_state)
        self.accumulated_action.fill(0.0)
        self.clear_contact_sensor()
        self.episode_step = 0
        self.reset_cube_orientation_w = self.sim.rigid_body_orientation
        self.hold_start_step = None
        self.lifted_with_contacts = False
        zero = np.float32(0.0)
        self.episode = {
            "is_success": False,
            "failure_reason": "none",
            "lift_height": zero,
            "height_loss": zero,
            "cube_xy_displacement": zero,
            "orientation_error_deg": zero,
            "max_lift_height": zero,
            "max_grasped_lift_height": zero,
            "max_cube_xy_displacement": zero,
            "max_orientation_error_deg": zero,
            "hold_duration": zero,
            "max_hold_duration": zero,
            "fingertip_penetration": zero,
            "max_fingertip_penetration": zero,
            "bilateral_contact": False,
            "fell": False,
            "has_fallen": False,
            "fall_rl_step": 0,
            "fall_elapsed_seconds": zero,
            "fall_orientation_error_deg": zero,
            "fall_distance_from_initial_position": zero,
            "fall_height_from_initial_position": zero,
            "fall_xy_displacement": zero,
        }
        self.reward_terms = dict.fromkeys((*self.config["reward"], "total"), zero)
        sensors = self.sensor_means()
        self.last_observation = self.observation(sensors)
        return self.last_observation.copy(), self.info(sensors)

    def step(self, action):
        targets = self.action_targets(action, self.accumulated_action)
        failed_physics = self.advance(targets)
        sensors = self.sensor_means()
        if failed_physics:
            self.reward_terms = dict.fromkeys(self.reward_terms, np.float32(0.0))
            reward = -np.float32(self.config["reward"]["failure_penalty"])
            self.reward_terms.update(failure_penalty=reward, total=reward)
            observation = self.last_observation
        else:
            observation = self.observation(sensors)
            if not np.all(np.isfinite(observation)):
                self.episode.update(failure_reason="non_finite_state", is_success=False)
                observation = self.last_observation
            reward = self.reward()
        terminated = (
            self.episode["failure_reason"] != "none"
            or self.episode_step >= self.config["termination"]["episode_length_steps"]
        )
        self.last_observation = observation.copy()
        return observation, reward, terminated, False, self.info(sensors)

    def advance(self, targets):
        """Advance physics and criteria, returning whether the state became nonfinite."""
        self.sim.set_joint_position_targets(targets)
        self.episode_step += 1
        self.episode["fell"] = False
        status, self.normal_force_sample_index, penetration = self.sim.step_with_contact_sensors(
            self.config["action"]["decimation"],
            self.contact_sensor_link_ids,
            self.normal_force_samples_w,
            self.joint_wrench_samples_w,
            self.normal_force_sample_index,
            self.contact_positions_w,
        )
        self.episode["fingertip_penetration"] = penetration
        self.episode["max_fingertip_penetration"] = max(
            self.episode["max_fingertip_penetration"], penetration
        )
        if status != sim.StepStatus.OK or not np.isfinite(self.joint_wrench_samples_w).all():
            self.episode["failure_reason"] = "non_finite_state"
        else:
            self.check_criteria(
                self.sim.rigid_body_position,
                self.sim.rigid_body_orientation,
                self.normal_force_samples_w[self.normal_force_sample_index - 1],
            )
        if self.episode["failure_reason"] == "non_finite_state":
            self.hold_start_step = None
            self.episode["hold_duration"] = np.float32(0.0)
            self.episode["is_success"] = False
            self.clear_contact_sensor()
            return True
        return False

    def check_criteria(self, position, orientation, forces):
        termination, episode = self.config["termination"], self.episode
        angle = np.degrees(orientation_error(orientation, self.reset_cube_orientation_w))
        if not np.isfinite(forces).all():
            episode["failure_reason"] = "non_finite_state"
            return
        displacement = position - self.initial_state["rigid_position"]
        previous_height = episode["lift_height"]
        for name, value in (
            ("lift_height", displacement[2]),
            ("cube_xy_displacement", np.linalg.norm(displacement[:2])),
            ("orientation_error_deg", angle),
        ):
            episode[name] = value
            episode[f"max_{name}"] = max(episode[f"max_{name}"], value)
        episode["bilateral_contact"] = bool(np.all(np.linalg.norm(forces, axis=1) > 0.0))
        if episode["bilateral_contact"]:
            episode["max_grasped_lift_height"] = max(
                episode["max_grasped_lift_height"], episode["lift_height"]
            )
        episode["height_loss"] = np.maximum(
            episode["max_grasped_lift_height"] - episode["lift_height"],
            np.float32(0.0),
        )
        if episode["bilateral_contact"] and episode["lift_height"] > 0.0:
            self.lifted_with_contacts = True
        if (
            self.lifted_with_contacts
            and not episode["bilateral_contact"]
            and not episode["has_fallen"]
            and episode["lift_height"] < previous_height
        ):
            episode.update(
                fell=True,
                has_fallen=True,
                failure_reason="fall",
                fall_rl_step=self.episode_step,
                fall_elapsed_seconds=self.episode_step
                * np.float32(self.sim.physics_dt)
                * self.config["action"]["decimation"],
                fall_orientation_error_deg=angle,
                fall_distance_from_initial_position=np.linalg.norm(displacement),
                fall_height_from_initial_position=episode["lift_height"],
                fall_xy_displacement=episode["cube_xy_displacement"],
            )
        if angle >= self.orientation_failure_degrees:
            episode["failure_reason"] = "orientation_error"
        elif episode["cube_xy_displacement"] > termination["maximum_horizontal_displacement"]:
            episode["failure_reason"] = "horizontal_drift"
        if (
            episode["lift_height"] < termination["minimum_lift_height"]
            or not episode["bilateral_contact"]
        ):
            self.hold_start_step = None
        elif self.hold_start_step is None:
            self.hold_start_step = self.episode_step
        episode["hold_duration"] = (
            (self.episode_step - self.hold_start_step)
            * np.float32(self.sim.physics_dt)
            * self.config["action"]["decimation"]
            if self.hold_start_step is not None
            else np.float32(0.0)
        )
        episode["max_hold_duration"] = max(episode["max_hold_duration"], episode["hold_duration"])
        # Success and its bonus are measured only at the final RL step.
        episode["is_success"] = (
            self.episode_step >= termination["episode_length_steps"]
            and episode["failure_reason"] == "none"
            and episode["bilateral_contact"]
            and episode["lift_height"] > 0.0
            and angle < self.orientation_failure_degrees
        )
        if (
            self.episode_step >= termination["episode_length_steps"]
            and episode["failure_reason"] == "none"
            and not episode["is_success"]
        ):
            episode["failure_reason"] = "final_constraints"

    def sensor_means(self):
        return self.normal_force_samples_w.mean(axis=0), self.joint_wrench_samples_w.mean(axis=0)

    def observation(self, sensors=None):
        forces, wrenches = sensors or self.sensor_means()
        return self.observe(
            self.state(), self.episode_step, forces, wrenches, self.accumulated_action
        )

    def state(self):
        return (
            self.sim.joint_positions,
            self.sim.joint_velocities,
            self.sim.rigid_body_position,
            self.sim.rigid_body_orientation,
            self.sim.rigid_body_linear_velocity,
            self.sim.rigid_body_angular_velocity,
        )

    def observe(self, state, steps, forces, wrenches, accumulated_action):
        """Calculate observations for one state or a batch of states."""
        positions, velocities, cube_position, cube_orientation, linear, angular = state
        config, termination = self.config["observation"], self.config["termination"]
        displacement = cube_position - self.initial_state["rigid_position"]
        displacement /= np.array(
            [config["horizontal_displacement_scale"]] * 2 + [termination["minimum_lift_height"]],
            dtype=np.float32,
        )
        _, relative = relative_quaternion(cube_orientation, self.reset_cube_orientation_w)
        observation = np.concatenate(
            (
                2.0 * (positions - self.joint_lower) / self.joint_span - 1.0,
                velocities * (1.0 / config["joint_velocity_bound"]),
                displacement,
                np.asarray(steps, dtype=np.float32)[..., None]
                / termination["episode_length_steps"],
                relative / np.sin(np.radians(np.float32(self.orientation_failure_degrees)) / 2.0),
                linear / config["linear_velocity_scale"],
                angular / config["angular_velocity_scale"],
                np.tanh(forces * config["contact_force_scale"]).reshape(*forces.shape[:-2], -1),
                np.tanh(
                    wrenches
                    * np.array(
                        [config["joint_wrench_force_scale"]] * 3
                        + [config["joint_wrench_torque_scale"]] * 3,
                        dtype=np.float32,
                    )
                ).reshape(*wrenches.shape[:-2], -1),
                accumulated_action,
            ),
            axis=-1,
        )
        return np.clip(observation, -1.0, 1.0)

    def action_targets(self, action, accumulated_action):
        """Update one action or a batch in place and return joint targets."""
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        accumulated_action[:] = np.clip(
            accumulated_action + self.config["action"]["residual_action_coefficient"] * action,
            -1.0,
            1.0,
        )
        return self.joint_lower + 0.5 * (accumulated_action + 1.0) * self.joint_span

    def reward(self):
        self.reward_terms = self.calculate_rewards(self.episode)
        return self.reward_terms["total"]

    def calculate_rewards(self, episode):
        """Calculate reward terms for one episode or a batch of episodes."""
        config = self.config["reward"]
        height_mm = episode["lift_height"] * 1000.0
        failed = episode["failure_reason"] != "none"
        grasped = np.logical_and(np.logical_not(failed), episode["bilateral_contact"])
        terms = {
            "lift_progress": np.where(grasped, config["lift_progress"] * np.abs(height_mm), 0.0),
            "drift_penalty": np.where(
                failed, 0.0, -config["drift_penalty"] * episode["cube_xy_displacement"] * 1000.0
            ),
            "orientation_penalty": np.where(
                failed, 0.0, -config["orientation_penalty"] * episode["orientation_error_deg"]
            ),
            "final_lift": np.where(episode["is_success"], config["final_lift"] * height_mm, 0.0),
            "success_bonus": np.float32(config["success_bonus"]) * episode["is_success"],
            "failure_penalty": -np.float32(config["failure_penalty"]) * failed,
        }
        terms["total"] = sum(terms.values())
        return terms

    def clear_contact_sensor(self):
        self.normal_force_samples_w.fill(0.0)
        self.joint_wrench_samples_w.fill(0.0)
        self.normal_force_sample_index = 0

    def info(self, sensors=None):
        forces, wrenches = sensors or self.sensor_means()
        return {
            **self.episode,
            "contact_force_magnitudes": np.linalg.norm(forces, axis=1),
            "joint_wrenches_w": wrenches,
            "reward_terms": self.reward_terms.copy(),
            "elapsed_seconds": self.episode_step
            * np.float32(self.sim.physics_dt)
            * self.config["action"]["decimation"],
        }
