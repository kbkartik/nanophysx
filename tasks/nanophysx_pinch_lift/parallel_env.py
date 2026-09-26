import multiprocessing

import numpy as np
from pinch_lift_env import NanoPinchLiftEnv


class TaskBatch:
    """Batch task math while sharing the scalar environment calculations."""

    def __init__(self, environments):
        self.environments = environments
        self.accumulated_actions = np.stack([env.accumulated_action for env in environments])
        self.force_samples = np.stack([env.normal_force_samples_w for env in environments])
        self.observations = np.stack([env.last_observation for env in environments])
        for index, environment in enumerate(environments):
            environment.accumulated_action = self.accumulated_actions[index]
            environment.normal_force_samples_w = self.force_samples[index]

    def reset(self, index, seed=None):
        environment = self.environments[index]
        self.observations[index], _ = environment.reset(seed=seed)
        self.accumulated_actions[index] = environment.accumulated_action
        environment.accumulated_action = self.accumulated_actions[index]

    def step(self, actions):
        environment = self.environments[0]
        config = environment.config
        actions = np.clip(actions, -1.0, 1.0)
        self.accumulated_actions[:] = np.clip(
            self.accumulated_actions + config["action"]["residual_action_coefficient"] * actions,
            -1.0,
            1.0,
        )
        lower = environment.sim.joint_position_lower
        span = environment.sim.joint_position_upper - lower
        targets = lower + 0.5 * (self.accumulated_actions + 1.0) * span
        failed_physics = np.array(
            [env.advance(target) for env, target in zip(self.environments, targets)]
        )
        state = [np.stack(parts) for parts in zip(*(env.state() for env in self.environments))]
        steps = np.array([env.episode_step for env in self.environments], dtype=np.float32)
        forces = self.force_samples.mean(axis=1)
        observations = environment.observe(state, steps, forces, self.accumulated_actions)
        failed_observation = ~np.isfinite(observations).all(axis=1)
        for index in np.flatnonzero(failed_observation & ~failed_physics):
            self.environments[index].episode["failure_reason"] = "non_finite_state"
        failed = failed_physics | failed_observation
        observations[failed] = self.observations[failed]
        self.observations[:] = observations
        episode = {
            name: np.array([env.episode[name] for env in self.environments])
            for name in (
                "lift_height",
                "cube_xy_displacement",
                "orientation_error_deg",
                "bilateral_contact",
                "horizontal_penalty_active",
                "is_success",
                "failure_reason",
            )
        }
        holding = np.array([env.hold_start_step is not None for env in self.environments])
        elapsed = np.float32(environment.sim.physics_dt) * config["action"]["decimation"]
        terms = environment.calculate_rewards(actions, elapsed, forces, episode, holding)
        for values in terms.values():
            values[failed_physics] = 0.0
        terms["failure_penalty"][failed_physics] = -np.float32(config["reward"]["failure_penalty"])
        terms["total"][failed_physics] = terms["failure_penalty"][failed_physics]
        terminations = (episode["failure_reason"] != "none") | episode["is_success"]
        truncations = ~terminations & (steps >= config["termination"]["episode_length_steps"])
        return (
            self.observations,
            terms["total"],
            terminations,
            truncations,
            np.linalg.norm(forces, axis=2),
            np.column_stack(list(terms.values())),
        )


def run_shard(connection, config, start, count):
    environments = [NanoPinchLiftEnv(config) for _ in range(count)]
    environment = environments[0]
    task = TaskBatch(environments)
    connection.send(
        (
            environment.observation_space,
            environment.action_space,
            tuple(environment.reward_terms),
        )
    )
    observations = task.observations
    running_returns = np.zeros(count, dtype=np.float32)
    running_lengths = np.zeros(count, dtype=np.int32)
    info = {
        "final_observation": np.zeros_like(observations),
        "finished": np.zeros(count, dtype=np.bool_),
        "episode_return": np.zeros(count, dtype=np.float32),
        "episode_length": np.zeros(count, dtype=np.int32),
        "is_success": np.zeros(count, dtype=np.bool_),
        "contact_force_magnitudes": np.zeros(
            (count, len(config["environment"]["contact_sensor_link_names"])), dtype=np.float32
        ),
        "reward_terms": np.zeros((count, len(environment.reward_terms)), dtype=np.float32),
    }

    while True:
        command, payload = connection.recv()
        if command == "close":
            break
        if command == "reset":
            running_returns.fill(0.0)
            running_lengths.fill(0)
            for index in range(count):
                task.reset(index, seed=payload + start + index)
            connection.send(observations)
        else:
            observations, rewards, terminations, truncations, magnitudes, terms = task.step(payload)
            running_returns += rewards
            running_lengths += 1
            info["finished"][:] = terminations | truncations
            info["episode_return"][:] = running_returns
            info["episode_length"][:] = running_lengths
            info["is_success"][:] = [env.episode["is_success"] for env in environments]
            info["contact_force_magnitudes"][:] = magnitudes
            info["reward_terms"][:] = terms
            for index in np.flatnonzero(info["finished"]):
                # Copy terminal measurements before reset clears the environment buffers.
                info["final_observation"][index] = observations[index]
                task.reset(index)
                running_returns[index] = 0.0
                running_lengths[index] = 0
            connection.send((observations, rewards, terminations, truncations, info))
    connection.close()


class ParallelEnv:
    """Run physics in processes and batch task calculations within each worker."""

    def __init__(self, config, num_envs, num_workers):
        context = multiprocessing.get_context("spawn")
        self.shards = tuple(
            (worker * num_envs // num_workers, (worker + 1) * num_envs // num_workers)
            for worker in range(num_workers)
        )
        self.connections = []
        self.processes = []
        for start, stop in self.shards:
            parent_connection, child_connection = context.Pipe()
            process = context.Process(
                target=run_shard,
                args=(child_connection, config, start, stop - start),
                daemon=True,
            )
            process.start()
            child_connection.close()
            self.connections.append(parent_connection)
            self.processes.append(process)
        descriptions = [connection.recv() for connection in self.connections]
        (
            self.single_observation_space,
            self.single_action_space,
            self.reward_term_names,
        ) = descriptions[0]
        self.contact_force_metric_names = tuple(
            f"{name}_magnitude" for name in config["environment"]["contact_sensor_link_names"]
        )

    def reset(self, seed):
        for connection in self.connections:
            connection.send(("reset", seed))
        return np.concatenate([connection.recv() for connection in self.connections])

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if not np.all(np.isfinite(actions)):
            raise ValueError("actions must contain only finite values")
        for connection, (start, stop) in zip(self.connections, self.shards):
            connection.send(("step", actions[start:stop]))
        results = [connection.recv() for connection in self.connections]
        arrays = [np.concatenate([result[index] for result in results]) for index in range(4)]
        info = {
            name: np.concatenate([result[4][name] for result in results]) for name in results[0][4]
        }
        return *arrays, info

    def close(self):
        for connection in self.connections:
            connection.send(("close", None))
        for process in self.processes:
            process.join()
        for connection in self.connections:
            connection.close()
