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
        if self.advance(targets):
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

    def advance(self, targets):
        """Advance physics and criteria, returning whether the state became nonfinite."""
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
            return True
        return False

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
        return self.observe(
            self.state(),
            self.episode_step,
            self.normal_force_samples_w.mean(axis=0),
            self.accumulated_action,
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

    def observe(self, state, steps, forces, accumulated_action):
        """Calculate observations for one state or a batch of states."""
        positions, velocities, cube_position, cube_orientation, linear, angular = state
        config, termination = self.config["observation"], self.config["termination"]
        lower = self.sim.joint_position_lower
        span = self.sim.joint_position_upper - lower
        displacement = cube_position - self.initial_state["rigid_position"]
        displacement /= np.array(
            [config["horizontal_displacement_scale"]] * 2 + [termination["minimum_lift_height"]],
            dtype=np.float32,
        )
        _, relative = relative_quaternion(cube_orientation, self.reset_cube_orientation_w)
        observation = np.concatenate(
            (
                2.0 * (positions - lower) / span - 1.0,
                velocities * (1.0 / config["joint_velocity_bound"]),
                displacement,
                np.asarray(steps, dtype=np.float32)[..., None]
                / termination["episode_length_steps"],
                relative
                / np.sin(
                    np.radians(np.float32(termination["maximum_orientation_error_degrees"])) / 2.0
                ),
                linear / config["linear_velocity_scale"],
                angular / config["angular_velocity_scale"],
                np.tanh(forces * config["contact_force_scale"]).reshape(*forces.shape[:-2], -1),
                accumulated_action,
            ),
            axis=-1,
        )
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
        self.reward_terms = self.calculate_rewards(
            action,
            elapsed,
            self.normal_force_samples_w.mean(axis=0),
            self.episode,
            self.hold_start_step is not None,
        )
        return self.reward_terms["total"]

    def calculate_rewards(self, action, elapsed, forces, episode, holding):
        """Calculate reward terms for one episode or a batch of episodes."""
        config, termination = self.config["reward"], self.config["termination"]
        magnitudes = np.linalg.norm(forces, axis=-1)
        active = np.all(magnitudes > 0.0, axis=-1)
        opposition = np.zeros(magnitudes.shape[:-1], dtype=np.float32)
        np.divide(
            -np.sum(forces[..., 0, :] * forces[..., 1, :], axis=-1),
            np.prod(magnitudes, axis=-1),
            out=opposition,
            where=active,
        )
        pinch = np.min(np.tanh(magnitudes / config["contact_force_scale"]), axis=-1)
        pinch = np.where(active, pinch * np.clip(opposition, 0.0, 1.0), np.float32(0.0))
        lift = np.clip(episode["lift_height"] / termination["minimum_lift_height"], 0.0, 1.0)
        drift = (
            episode["cube_xy_displacement"]
            / self.config["observation"]["horizontal_displacement_scale"]
        )
        rotation = (
            episode["orientation_error_deg"] / termination["maximum_orientation_error_degrees"]
        )
        terms = {
            "contact_pinch": elapsed * config["contact_pinch"] * pinch,
            "lift": elapsed * config["lift_height"] * lift * episode["bilateral_contact"],
            "cube_xy_drift_penalty": -elapsed
            * episode["horizontal_penalty_active"]
            * config["cube_xy_drift_penalty"]
            * drift**2,
            "orientation_penalty": -elapsed * config["orientation_penalty"] * rotation**2,
            "hold": elapsed * config["hold"] * holding,
            "residual_action_penalty": -elapsed
            * config["residual_action_penalty"]
            * np.sum(action * action, axis=-1),
            "step_penalty": np.full_like(pinch, -elapsed * config["step_penalty"]),
            "success_bonus": np.float32(config["success_bonus"]) * episode["is_success"],
            "failure_penalty": -np.float32(config["failure_penalty"])
            * (episode["failure_reason"] != "none"),
        }
        terms["total"] = sum(terms.values())
        return terms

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
