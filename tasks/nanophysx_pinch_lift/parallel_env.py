import multiprocessing

import numpy as np
from pinch_lift_env import NanoPinchLiftEnv


def run_shard(connection, config, start, count):
    environments = [NanoPinchLiftEnv(config) for _ in range(count)]
    environment = environments[0]
    connection.send(
        (
            environment.observation_space,
            environment.action_space,
            tuple(environment.reward_terms),
        )
    )
    observations = np.zeros((count, *environment.observation_space.shape), dtype=np.float32)
    rewards = np.zeros(count, dtype=np.float32)
    terminations = np.zeros(count, dtype=np.bool_)
    truncations = np.zeros(count, dtype=np.bool_)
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
            for index, environment in enumerate(environments):
                observations[index], _ = environment.reset(seed=payload + start + index)
            connection.send(observations)
        else:
            for index, environment in enumerate(environments):
                observation, reward, terminated, truncated, result = environment.step(
                    payload[index]
                )
                observations[index] = observation
                rewards[index] = reward
                terminations[index] = terminated
                truncations[index] = truncated
                running_returns[index] += reward
                running_lengths[index] += 1
                finished = terminated or truncated
                info["finished"][index] = finished
                info["episode_return"][index] = running_returns[index]
                info["episode_length"][index] = running_lengths[index]
                for name in ("is_success", "contact_force_magnitudes"):
                    info[name][index] = result[name]
                info["reward_terms"][index] = list(result["reward_terms"].values())
                if finished:
                    # Copy terminal measurements before reset clears the environment buffers.
                    info["final_observation"][index] = observation
                    observations[index], _ = environment.reset()
                    running_returns[index] = 0.0
                    running_lengths[index] = 0
            connection.send((observations, rewards, terminations, truncations, info))
    connection.close()


class ParallelEnv:
    """Run the scalar task in processes, with one decimation block per environment step."""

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
