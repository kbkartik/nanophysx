from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pinch_lift_env import REWARD_METRIC_NAMES, REWARD_TERM_NAMES, NanoPinchLiftEnv


class ParallelEnv:
    """Step fixed groups of environments on a small thread pool."""

    def __init__(self, config: dict, num_envs: int, num_workers: int) -> None:
        self.environments = [NanoPinchLiftEnv(config) for _ in range(num_envs)]
        self.single_observation_space = self.environments[0].observation_space
        self.single_action_space = self.environments[0].action_space
        observation_shape = (num_envs, *self.single_observation_space.shape)
        action_shape = (num_envs, *self.single_action_space.shape)

        self.actions = np.zeros(action_shape, dtype=np.float32)
        self.observations = np.zeros(observation_shape, dtype=np.float32)
        self.rewards = np.zeros(num_envs, dtype=np.float32)
        self.terminations = np.zeros(num_envs, dtype=np.bool_)
        self.truncations = np.zeros(num_envs, dtype=np.bool_)
        self.final_observations = np.zeros(observation_shape, dtype=np.float32)
        self.running_returns = np.zeros(num_envs, dtype=np.float32)
        self.running_lengths = np.zeros(num_envs, dtype=np.int32)
        self.finished = np.zeros(num_envs, dtype=np.bool_)
        self.finished_returns = np.zeros(num_envs, dtype=np.float32)
        self.finished_lengths = np.zeros(num_envs, dtype=np.int32)
        self.finished_success = np.zeros(num_envs, dtype=np.bool_)
        self.reward_metric_names = REWARD_METRIC_NAMES
        self.reward_term_names = REWARD_TERM_NAMES
        self.contact_force_metric_names = self.environments[0].contact_force_metric_names
        self.reward_metrics = np.zeros((num_envs, len(REWARD_METRIC_NAMES)), dtype=np.float32)
        self.reward_terms = np.zeros((num_envs, len(REWARD_TERM_NAMES)), dtype=np.float32)
        self.contact_force_magnitudes = np.zeros(
            (num_envs, len(self.contact_force_metric_names)), dtype=np.float32
        )
        self.shards = tuple(
            (worker * num_envs // num_workers, (worker + 1) * num_envs // num_workers)
            for worker in range(num_workers)
        )
        self.executor = ThreadPoolExecutor(max_workers=num_workers)

    def reset(self, seed: int) -> np.ndarray:
        self.running_returns.fill(0.0)
        self.running_lengths.fill(0)
        futures = [
            self.executor.submit(self.reset_shard, start, stop, seed) for start, stop in self.shards
        ]
        for future in futures:
            future.result()
        return self.observations

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != self.actions.shape:
            raise ValueError(f"actions must have shape {self.actions.shape}")
        self.actions[:] = actions
        self.finished.fill(False)
        futures = [
            self.executor.submit(self.step_shard, start, stop) for start, stop in self.shards
        ]
        for future in futures:
            future.result()
        info = {
            "final_observation": self.final_observations,
            "finished": self.finished,
            "episode_return": self.finished_returns,
            "episode_length": self.finished_lengths,
            "is_success": self.finished_success,
            "contact_force_magnitudes": self.contact_force_magnitudes,
            "reward_metrics": self.reward_metrics,
            "reward_terms": self.reward_terms,
        }
        return (
            self.observations,
            self.rewards,
            self.terminations,
            self.truncations,
            info,
        )

    def close(self) -> None:
        self.executor.shutdown(wait=True)

    def reset_shard(self, start: int, stop: int, seed: int) -> None:
        for index in range(start, stop):
            observation, _ = self.environments[index].reset(seed=seed + index)
            self.observations[index] = observation

    def step_shard(self, start: int, stop: int) -> None:
        for index in range(start, stop):
            observation, reward, terminated, truncated, info = self.environments[index].step(
                self.actions[index]
            )
            self.rewards[index] = reward
            self.terminations[index] = terminated
            self.truncations[index] = truncated
            self.contact_force_magnitudes[index] = info["contact_force_magnitudes"]
            self.reward_metrics[index] = info["reward_metrics"]
            self.reward_terms[index] = info["reward_terms"]
            self.running_returns[index] += reward
            self.running_lengths[index] += 1
            if terminated or truncated:
                self.final_observations[index] = observation
                self.finished[index] = True
                self.finished_returns[index] = self.running_returns[index]
                self.finished_lengths[index] = self.running_lengths[index]
                self.finished_success[index] = info["is_success"]
                observation, _ = self.environments[index].reset()
                self.running_returns[index] = 0.0
                self.running_lengths[index] = 0
            self.observations[index] = observation
