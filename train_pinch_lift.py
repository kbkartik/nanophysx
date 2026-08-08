from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
import yaml
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from pinch_lift_env import NanoPinchLiftEnv, PinchLiftEnvConfig


# PPO structure adapted from CleanRL v1.0.0b2 under the MIT License.
CLEANRL_REFERENCE = {
    "version": "v1.0.0b2",
    "source": "https://github.com/vwxyzjn/cleanrl/blob/v1.0.0b2/cleanrl/ppo_continuous_action.py",
}


@dataclass
class Args:
    seed: int
    total_timesteps: int
    learning_rate: float
    num_envs: int
    batch_size: int
    minibatch_size: int
    update_epochs: int
    gamma: float
    gae_lambda: float
    clip_coef: float
    clip_value_loss: bool
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    anneal_learning_rate: bool
    run_directory: str


@dataclass
class CommandLine:
    config: str = "rl_config.yaml"


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def layer_init(layer: nn.Linear, standard_deviation: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, standard_deviation)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Agent(nn.Module):
    def __init__(self, observation_size: int, action_size: int) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(observation_size, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), 1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(observation_size, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_size), 0.01),
        )
        self.actor_log_standard_deviation = nn.Parameter(torch.zeros(1, action_size))

    def value(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation)

    def action_and_value(
        self, observation: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(observation)
        log_standard_deviation = self.actor_log_standard_deviation.expand_as(mean)
        distribution = Normal(mean, torch.exp(log_standard_deviation))
        if action is None:
            action = distribution.sample()
        return (
            action,
            distribution.log_prob(action).sum(1),
            distribution.entropy().sum(1),
            self.critic(observation),
        )


def make_env(config: PinchLiftEnvConfig):
    def create():
        return gym.wrappers.RecordEpisodeStatistics(NanoPinchLiftEnv(config))

    return create


def load_config(path: Path) -> tuple[Args, PinchLiftEnvConfig]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("RL config must contain training and environment sections")
    training = document.get("training")
    environment = document.get("environment")
    if not isinstance(training, dict) or not isinstance(environment, dict):
        raise ValueError("RL config must contain training and environment mappings")

    training_fields = {item.name for item in fields(Args)}
    environment_fields = {item.name for item in fields(PinchLiftEnvConfig)}
    if set(training) != training_fields:
        raise ValueError("training keys must match the complete PPO configuration")
    if set(environment) != environment_fields:
        raise ValueError("environment keys must match the complete task configuration")
    return Args(**training), PinchLiftEnvConfig(**environment)


def validate_args(args: Args) -> tuple[int, int]:
    if args.num_envs <= 0 or args.batch_size <= 0 or args.minibatch_size <= 0:
        raise ValueError("num_envs, batch_size, and minibatch_size must be positive")
    if args.batch_size % args.num_envs != 0:
        raise ValueError("batch_size must be divisible by num_envs")
    if args.batch_size % args.minibatch_size != 0:
        raise ValueError("batch_size must be divisible by minibatch_size")
    if args.minibatch_size <= 1:
        raise ValueError("each PPO minibatch must contain at least two samples")
    iterations = args.total_timesteps // args.batch_size
    if iterations <= 0:
        raise ValueError("total_timesteps must contain at least one rollout batch")
    return args.batch_size // args.num_envs, iterations


def log_finished_episodes(writer: SummaryWriter, info: dict, global_step: int) -> None:
    final_info = info.get("final_info")
    if not isinstance(final_info, dict) or "episode" not in final_info:
        return
    episode = final_info["episode"]
    mask = np.asarray(episode.get("_r", np.zeros_like(episode["r"], dtype=bool)))
    for index in np.flatnonzero(mask):
        writer.add_scalar("charts/episodic_return", episode["r"][index], global_step)
        writer.add_scalar("charts/episodic_length", episode["l"][index], global_step)
        if "is_success" in final_info:
            writer.add_scalar(
                "charts/is_success", float(final_info["is_success"][index]), global_step
            )


def bootstrap_truncations(
    agent: Agent,
    reward: np.ndarray,
    truncation: np.ndarray,
    info: dict,
    gamma: float,
) -> None:
    indices = np.flatnonzero(truncation)
    if indices.size == 0:
        return
    final_observations = info.get("final_obs")
    if final_observations is None:
        raise RuntimeError("Gymnasium did not return final observations for truncation")
    observations = np.stack([final_observations[index] for index in indices]).astype(np.float32)
    with torch.no_grad():
        final_values = agent.value(torch.from_numpy(observations)).flatten().numpy()
    reward[indices] += gamma * final_values


def write_run_metadata(run_path: Path, args: Args, resolved_config: dict) -> dict:
    trainer_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metadata = {
        "cleanrl_reference": CLEANRL_REFERENCE,
        "trainer_sha256": trainer_hash,
        "arguments": asdict(args),
        "resolved_environment": resolved_config,
        "versions": {
            "torch": torch.__version__,
            "tensorboard": package_version("tensorboard"),
            "tyro": package_version("tyro"),
            "pyyaml": package_version("PyYAML"),
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }
    (run_path / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def train(args: Args, environment_config: PinchLiftEnvConfig) -> Path:
    rollout_steps, iterations = validate_args(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_name = f"pinch_lift__{args.seed}__{int(time.time())}"
    run_path = Path(args.run_directory) / run_name
    run_path.mkdir(parents=True, exist_ok=False)

    probe = NanoPinchLiftEnv(environment_config)
    resolved_config = probe.resolved_config
    probe.close()
    metadata = write_run_metadata(run_path, args, resolved_config)
    writer = SummaryWriter(run_path)
    writer.add_text("configuration/run", json.dumps(metadata, indent=2))

    vector_class = gym.vector.AsyncVectorEnv if args.num_envs > 1 else gym.vector.SyncVectorEnv
    environments = vector_class(
        [make_env(environment_config) for _ in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    if not isinstance(environments.single_action_space, gym.spaces.Box):
        raise RuntimeError("continuous PPO requires a Box action space")

    observation_size = int(np.prod(environments.single_observation_space.shape))
    action_size = int(np.prod(environments.single_action_space.shape))
    agent = Agent(observation_size, action_size)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1.0e-5)

    observations = torch.zeros((rollout_steps, args.num_envs, observation_size))
    actions = torch.zeros((rollout_steps, args.num_envs, action_size))
    log_probabilities = torch.zeros((rollout_steps, args.num_envs))
    rewards = torch.zeros((rollout_steps, args.num_envs))
    dones = torch.zeros((rollout_steps, args.num_envs))
    values = torch.zeros((rollout_steps, args.num_envs))

    next_observation, _ = environments.reset(seed=args.seed)
    next_observation_tensor = torch.from_numpy(next_observation)
    next_done = torch.zeros(args.num_envs)
    global_step = 0
    start_time = time.perf_counter()

    progress = trange(1, iterations + 1, desc="Training", unit="update")
    for iteration in progress:
        if args.anneal_learning_rate:
            fraction = 1.0 - (iteration - 1.0) / iterations
            optimizer.param_groups[0]["lr"] = fraction * args.learning_rate

        for step in range(rollout_steps):
            global_step += args.num_envs
            observations[step] = next_observation_tensor
            dones[step] = next_done
            with torch.no_grad():
                action, log_probability, _, value = agent.action_and_value(next_observation_tensor)
            actions[step] = action
            log_probabilities[step] = log_probability
            values[step] = value.flatten()

            next_observation, reward, termination, truncation, info = environments.step(
                action.numpy()
            )
            bootstrap_truncations(agent, reward, truncation, info, args.gamma)
            rewards[step] = torch.from_numpy(reward).float()
            next_done = torch.from_numpy(np.logical_or(termination, truncation)).float()
            next_observation_tensor = torch.from_numpy(next_observation)
            log_finished_episodes(writer, info, global_step)

        with torch.no_grad():
            next_value = agent.value(next_observation_tensor).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            last_advantage = torch.zeros(args.num_envs)
            for step in reversed(range(rollout_steps)):
                if step == rollout_steps - 1:
                    next_not_terminal = 1.0 - next_done
                    following_value = next_value
                else:
                    next_not_terminal = 1.0 - dones[step + 1]
                    following_value = values[step + 1]
                delta = (
                    rewards[step] + args.gamma * following_value * next_not_terminal - values[step]
                )
                last_advantage = (
                    delta + args.gamma * args.gae_lambda * next_not_terminal * last_advantage
                )
                advantages[step] = last_advantage
            returns = advantages + values

        batch_observations = observations.reshape((-1, observation_size))
        batch_actions = actions.reshape((-1, action_size))
        batch_log_probabilities = log_probabilities.reshape(-1)
        batch_advantages = advantages.reshape(-1)
        batch_returns = returns.reshape(-1)
        batch_values = values.reshape(-1)
        indices = np.arange(args.batch_size)
        clip_fractions: list[float] = []

        for _ in range(args.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, args.batch_size, args.minibatch_size):
                minibatch = indices[start : start + args.minibatch_size]
                _, new_log_probability, entropy, new_value = agent.action_and_value(
                    batch_observations[minibatch], batch_actions[minibatch]
                )
                log_ratio = new_log_probability - batch_log_probabilities[minibatch]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    clip_fractions.append(
                        float(((ratio - 1.0).abs() > args.clip_coef).float().mean())
                    )

                minibatch_advantage = batch_advantages[minibatch]
                minibatch_advantage = (minibatch_advantage - minibatch_advantage.mean()) / (
                    minibatch_advantage.std() + 1.0e-8
                )
                policy_loss = torch.max(
                    -minibatch_advantage * ratio,
                    -minibatch_advantage
                    * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef),
                ).mean()
                new_value = new_value.flatten()
                if args.clip_value_loss:
                    unclipped_value_loss = (new_value - batch_returns[minibatch]).pow(2)
                    clipped_value = batch_values[minibatch] + torch.clamp(
                        new_value - batch_values[minibatch],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    clipped_value_loss = (clipped_value - batch_returns[minibatch]).pow(2)
                    value_loss = 0.5 * torch.max(unclipped_value_loss, clipped_value_loss).mean()
                else:
                    value_loss = 0.5 * (new_value - batch_returns[minibatch]).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss - args.ent_coef * entropy_loss + args.vf_coef * value_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        elapsed = time.perf_counter() - start_time
        steps_per_second = int(global_step / elapsed)
        return_variance = torch.var(batch_returns)
        explained_variance = (
            1.0 - torch.var(batch_returns - batch_values) / return_variance
            if return_variance > 0.0
            else torch.tensor(0.0)
        )
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("charts/steps_per_second", steps_per_second, global_step)
        writer.add_scalar("losses/policy_loss", policy_loss.item(), global_step)
        writer.add_scalar("losses/value_loss", value_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/clip_fraction", np.mean(clip_fractions), global_step)
        writer.add_scalar("losses/explained_variance", explained_variance.item(), global_step)
        progress.set_postfix(steps=global_step, steps_per_second=steps_per_second)

    checkpoint = {
        "agent": agent.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metadata": metadata,
        "global_step": global_step,
    }
    torch.save(checkpoint, run_path / "checkpoint.pt")
    environments.close()
    writer.close()
    print(f"run={run_path} steps={global_step} steps_per_second={steps_per_second}")
    return run_path


if __name__ == "__main__":
    command_line = tyro.cli(CommandLine)
    training_config, environment_config = load_config(Path(command_line.config))
    train(training_config, environment_config)
