from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pinch_lift_env import NanoPinchLiftEnv


class ParallelEnv:
    """Step fixed groups of environments on a small thread pool."""

    def __init__(self, config: dict, num_envs: int, num_workers: int) -> None:
        self._environments = [NanoPinchLiftEnv(config) for _ in range(num_envs)]
        self.single_observation_space = self._environments[0].observation_space
        self.single_action_space = self._environments[0].action_space
        observation_shape = (num_envs, *self.single_observation_space.shape)
        action_shape = (num_envs, *self.single_action_space.shape)

        self._actions = np.zeros(action_shape, dtype=np.float32)
        self._observations = np.zeros(observation_shape, dtype=np.float32)
        self._rewards = np.zeros(num_envs, dtype=np.float32)
        self._terminations = np.zeros(num_envs, dtype=np.bool_)
        self._truncations = np.zeros(num_envs, dtype=np.bool_)
        self._final_observations = np.zeros(observation_shape, dtype=np.float32)
        self._running_returns = np.zeros(num_envs, dtype=np.float32)
        self._running_lengths = np.zeros(num_envs, dtype=np.int32)
        self._finished = np.zeros(num_envs, dtype=np.bool_)
        self._finished_returns = np.zeros(num_envs, dtype=np.float32)
        self._finished_lengths = np.zeros(num_envs, dtype=np.int32)
        self._finished_success = np.zeros(num_envs, dtype=np.bool_)
        self._shards = tuple(
            (worker * num_envs // num_workers, (worker + 1) * num_envs // num_workers)
            for worker in range(num_workers)
        )
        self._executor = ThreadPoolExecutor(max_workers=num_workers)

    def reset(self, seed: int) -> np.ndarray:
        self._running_returns.fill(0.0)
        self._running_lengths.fill(0)
        futures = [
            self._executor.submit(self._reset_shard, start, stop, seed)
            for start, stop in self._shards
        ]
        for future in futures:
            future.result()
        return self._observations

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != self._actions.shape:
            raise ValueError(f"actions must have shape {self._actions.shape}")
        self._actions[:] = actions
        self._finished.fill(False)
        futures = [
            self._executor.submit(self._step_shard, start, stop) for start, stop in self._shards
        ]
        for future in futures:
            future.result()
        info = {
            "final_observation": self._final_observations,
            "finished": self._finished,
            "episode_return": self._finished_returns,
            "episode_length": self._finished_lengths,
            "is_success": self._finished_success,
        }
        return (
            self._observations,
            self._rewards,
            self._terminations,
            self._truncations,
            info,
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def _reset_shard(self, start: int, stop: int, seed: int) -> None:
        for index in range(start, stop):
            observation, _ = self._environments[index].reset(seed=seed + index)
            self._observations[index] = observation

    def _step_shard(self, start: int, stop: int) -> None:
        for index in range(start, stop):
            observation, reward, terminated, truncated, info = self._environments[index].step(
                self._actions[index]
            )
            self._rewards[index] = reward
            self._terminations[index] = terminated
            self._truncations[index] = truncated
            self._running_returns[index] += reward
            self._running_lengths[index] += 1
            if terminated or truncated:
                self._final_observations[index] = observation
                self._finished[index] = True
                self._finished_returns[index] = self._running_returns[index]
                self._finished_lengths[index] = self._running_lengths[index]
                self._finished_success[index] = info["is_success"]
                observation, _ = self._environments[index].reset()
                self._running_returns[index] = 0.0
                self._running_lengths[index] = 0
            self._observations[index] = observation
