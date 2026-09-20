"""Pinch and lift MDP: actions, observations, rewards, and episode transitions."""

from pathlib import Path

import gymnasium as gym
import numpy as np

import nanosim as ns
from nanosim.mjcf import load_mjcf
from nanosim.model import parse_simulation


def relative_quaternion(q, reference):
    """Return the relative quaternion with a nonnegative scalar component."""
    q = np.asarray(q, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    scalar = np.dot(q, reference)
    vector = reference[0] * q[1:] - q[0] * reference[1:] - np.cross(reference[1:], q[1:])
    vector *= 1.0 if scalar >= 0.0 else -1.0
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
        scene_path = Path(__file__).resolve().parents[1] / "pinch_lift_models" / "pinch_lift.xml"
        inputs, physical_link_ids, _ = parse_simulation(
            load_mjcf(scene_path), config["environment"]
        )
        self.sim = ns.Simulation(inputs)
        self.initial_state = inputs["initial_state"]
        self.hand_physical_link_ids = tuple(physical_link_ids.values())
        self.contact_sensor_link_ids = [
            physical_link_ids[name] for name in config["environment"]["contact_sensor_link_names"]
        ]
        sensor_count = len(self.contact_sensor_link_ids)
        # The sensor API requires a position buffer, but this task only reads forces.
        self.contact_positions_w = np.empty((sensor_count, 0, 3), dtype=np.float32)
        self.normal_force_samples_w = np.zeros((3, sensor_count, 3), dtype=np.float32)
        dof_count = len(self.sim.joint_positions)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (dof_count,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (3 * dof_count + 19,), dtype=np.float32)
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(self.initial_state)
        self.accumulated_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.clear_contact_sensor()
        self.episode_step = 0
        self.reset_cube_orientation_w = self.sim.rigid_body_orientation
        self.hold_start_step = None
        zero = np.float32(0.0)
        self.episode = {
            "is_success": False,
            "failure_reason": "none",
            "lift_height": zero,
            "cube_xy_displacement": zero,
            "orientation_error_deg": zero,
            "max_lift_height": zero,
            "max_cube_xy_displacement": zero,
            "max_orientation_error_deg": zero,
            "hold_duration": zero,
            "max_hold_duration": zero,
            "bilateral_contact": False,
            "horizontal_penalty_active": False,
        }
        self.reward(self.accumulated_action, zero)
        self.last_observation = self.observation()
        return self.last_observation.copy(), self.info()

    def step(self, action):
        action, targets = self.action_targets(action)
        self.sim.set_joint_position_targets(targets)
        self.episode_step += 1
        status, self.normal_force_sample_index = self.sim.step_with_contact_sensors(
            self.config["action"]["decimation"],
            self.contact_sensor_link_ids,
            self.normal_force_samples_w,
            self.normal_force_sample_index,
            self.contact_positions_w,
        )
        if status != ns.StepStatus.OK:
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
            self.clear_contact_sensor()
            self.reward_terms = dict.fromkeys(self.reward_terms, np.float32(0.0))
            reward = -np.float32(self.config["reward"]["failure_penalty"])
            self.reward_terms.update(failure_penalty=reward, total=reward)
            observation = self.last_observation
        else:
            observation = self.observation()
            if not np.all(np.isfinite(observation)):
                self.episode["failure_reason"] = "non_finite_state"
                observation = self.last_observation
            reward = self.reward(
                action, np.float32(self.sim.physics_dt) * self.config["action"]["decimation"]
            )
        terminated = self.episode["failure_reason"] != "none" or self.episode["is_success"]
        truncated = (
            not terminated
            and self.episode_step >= self.config["termination"]["episode_length_steps"]
        )
        self.last_observation = observation.copy()
        return observation, reward, terminated, truncated, self.info()

    def check_criteria(self, position, orientation, forces):
        termination, episode = self.config["termination"], self.episode
        angle = np.degrees(orientation_error(orientation, self.reset_cube_orientation_w))
        if not np.isfinite(forces).all():
            episode["failure_reason"] = "non_finite_state"
            return
        displacement = position - self.initial_state["rigid_position"]
        for name, value in (
            ("lift_height", displacement[2]),
            ("cube_xy_displacement", np.linalg.norm(displacement[:2])),
            ("orientation_error_deg", angle),
        ):
            episode[name] = value
            episode[f"max_{name}"] = max(episode[f"max_{name}"], value)
        episode["bilateral_contact"] = bool(np.all(np.linalg.norm(forces, axis=1) > 0.0))
        if episode["lift_height"] >= self.config["reward"]["horizontal_penalty_start_height"]:
            episode["horizontal_penalty_active"] = True
        if angle >= termination["maximum_orientation_error_degrees"]:
            episode["failure_reason"] = "orientation_error"
        qualified = (
            episode["failure_reason"] == "none"
            and episode["bilateral_contact"]
            and episode["lift_height"] >= termination["minimum_lift_height"]
        )
        if not qualified:
            self.hold_start_step = None
        elif self.hold_start_step is None:
            self.hold_start_step = self.episode_step
        episode["hold_duration"] = (
            (self.episode_step - self.hold_start_step)
            * np.float32(self.sim.physics_dt)
            * self.config["action"]["decimation"]
            if qualified
            else np.float32(0.0)
        )
        episode["max_hold_duration"] = max(episode["max_hold_duration"], episode["hold_duration"])
        episode["is_success"] = (
            qualified and episode["hold_duration"] >= termination["hold_seconds"]
        )

    def observation(self):
        config, termination = self.config["observation"], self.config["termination"]
        lower = self.sim.joint_position_lower
        span = self.sim.joint_position_upper - lower
        displacement = self.sim.rigid_body_position - self.initial_state["rigid_position"]
        displacement /= np.array(
            [config["horizontal_displacement_scale"]] * 2 + [termination["minimum_lift_height"]],
            dtype=np.float32,
        )
        _, relative = relative_quaternion(
            self.sim.rigid_body_orientation, self.reset_cube_orientation_w
        )
        observation = np.r_[
            2.0 * (self.sim.joint_positions - lower) / span - 1.0,
            self.sim.joint_velocities * (1.0 / config["joint_velocity_bound"]),
            displacement,
            np.float32(self.episode_step) / termination["episode_length_steps"],
            relative
            / np.sin(
                np.radians(np.float32(termination["maximum_orientation_error_degrees"])) / 2.0
            ),
            self.sim.rigid_body_linear_velocity / config["linear_velocity_scale"],
            self.sim.rigid_body_angular_velocity / config["angular_velocity_scale"],
            np.tanh(
                self.normal_force_samples_w.mean(axis=0) * config["contact_force_scale"]
            ).ravel(),
            self.accumulated_action,
        ]
        return np.clip(observation, -1.0, 1.0)

    def action_targets(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        self.accumulated_action[:] = np.clip(
            self.accumulated_action + self.config["action"]["residual_action_coefficient"] * action,
            -1.0,
            1.0,
        )
        lower = self.sim.joint_position_lower
        targets = lower + 0.5 * (self.accumulated_action + 1.0) * (
            self.sim.joint_position_upper - lower
        )
        return action, targets

    def reward(self, action, elapsed):
        config, termination, episode = (
            self.config["reward"],
            self.config["termination"],
            self.episode,
        )
        forces = self.normal_force_samples_w.mean(axis=0)
        magnitudes = np.linalg.norm(forces, axis=1)
        pinch = np.float32(0.0)
        if np.all(magnitudes > 0.0):
            opposition = np.clip(-np.dot(forces[0], forces[1]) / np.prod(magnitudes), 0.0, 1.0)
            pinch = np.min(np.tanh(magnitudes / config["contact_force_scale"])) * opposition
        lift = np.clip(episode["lift_height"] / termination["minimum_lift_height"], 0.0, 1.0)
        drift = (
            episode["cube_xy_displacement"]
            / self.config["observation"]["horizontal_displacement_scale"]
        )
        rotation = (
            episode["orientation_error_deg"] / termination["maximum_orientation_error_degrees"]
        )
        self.reward_terms = {
            "contact_pinch": elapsed * config["contact_pinch"] * pinch,
            "lift": elapsed * config["lift_height"] * lift * episode["bilateral_contact"],
            "cube_xy_drift_penalty": -elapsed
            * episode["horizontal_penalty_active"]
            * config["cube_xy_drift_penalty"]
            * drift**2,
            "orientation_penalty": -elapsed * config["orientation_penalty"] * rotation**2,
            "hold": elapsed * config["hold"] * (self.hold_start_step is not None),
            "residual_action_penalty": -elapsed
            * config["residual_action_penalty"]
            * np.dot(action, action),
            "step_penalty": -elapsed * config["step_penalty"],
            "success_bonus": np.float32(config["success_bonus"]) * episode["is_success"],
            "failure_penalty": -np.float32(config["failure_penalty"])
            * (episode["failure_reason"] != "none"),
        }
        self.reward_terms["total"] = sum(self.reward_terms.values())
        return self.reward_terms["total"]

    def clear_contact_sensor(self):
        self.normal_force_samples_w.fill(0.0)
        self.normal_force_sample_index = 0

    def info(self):
        return {
            **self.episode,
            "contact_force_magnitudes": np.linalg.norm(
                self.normal_force_samples_w.mean(axis=0), axis=1
            ),
            "reward_terms": self.reward_terms.copy(),
            "elapsed_seconds": self.episode_step
            * np.float32(self.sim.physics_dt)
            * self.config["action"]["decimation"],
        }
