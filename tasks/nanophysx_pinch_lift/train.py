from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from parallel_env import ParallelEnv
from pinch_lift_env import load_rl_config
from policy import Agent
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from nanosim.model import CONTACT_RESPONSE_MODES

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> tuple[SimpleNamespace, dict]:
    config = load_rl_config(path)
    return SimpleNamespace(**config["training"]), config["environment"]


def training_shape(args: SimpleNamespace) -> tuple[int, int]:
    sizes = (
        args.num_envs,
        args.num_workers,
        args.rollout_steps,
        args.minibatch_size,
        args.update_epochs,
        args.ppo_updates,
    )
    if min(sizes) <= 0 or args.minibatch_size <= 1:
        raise ValueError("environment, rollout, minibatch, and update sizes must be positive")
    if args.num_workers > args.num_envs:
        raise ValueError("num_workers must not exceed num_envs")
    batch_size = args.num_envs * args.rollout_steps
    if batch_size % args.minibatch_size != 0:
        raise ValueError("rollout batch must be divisible by minibatch_size")
    total_timesteps = args.ppo_updates * batch_size
    return batch_size, total_timesteps


def log_finished_episodes(writer: SummaryWriter, info: dict, global_step: int) -> None:
    indices = np.flatnonzero(info["finished"])
    if indices.size == 0:
        return
    writer.add_scalar(
        "charts/episodic_return", np.mean(info["episode_return"][indices]), global_step
    )
    writer.add_scalar(
        "charts/episodic_length", np.mean(info["episode_length"][indices]), global_step
    )
    writer.add_scalar("charts/is_success", np.mean(info["is_success"][indices]), global_step)


def log_means(
    writer: SummaryWriter,
    prefix: str,
    names: tuple[str, ...],
    sums: np.ndarray,
    count: int,
    global_step: int,
) -> None:
    for name, value in zip(names, sums / count):
        writer.add_scalar(f"{prefix}/mean_{name}", value, global_step)


def bootstrap_truncations(
    agent: Agent,
    reward: np.ndarray,
    truncation: np.ndarray,
    final_observation: np.ndarray,
    gamma: float,
    device: torch.device,
) -> None:
    indices = np.flatnonzero(truncation)
    if indices.size == 0:
        return
    with torch.no_grad():
        observations = torch.from_numpy(final_observation[indices]).to(device)
        final_values = agent.value(observations).flatten().cpu().numpy()
    reward[indices] += gamma * final_values


def train(args: SimpleNamespace, environment_config: dict) -> Path:
    batch_size, total_timesteps = training_shape(args)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device} ppo_updates={args.ppo_updates} total_timesteps={total_timesteps}")

    run_name = (
        f"nanophysx_pinch_lift__{environment_config['solver']}__"
        f"{environment_config['contact_response_mode']}__{args.seed}__{int(time.time())}"
    )
    run_path = ROOT / "runs" / run_name
    run_path.mkdir(parents=True, exist_ok=False)
    writer = SummaryWriter(run_path)
    environments = ParallelEnv(environment_config, args.num_envs, args.num_workers)

    observation_size = environments.single_observation_space.shape[0]
    action_size = environments.single_action_space.shape[0]
    agent = Agent(observation_size, action_size).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1.0e-5)

    observations = torch.zeros((args.rollout_steps, args.num_envs, observation_size), device=device)
    actions = torch.zeros((args.rollout_steps, args.num_envs, action_size), device=device)
    log_probabilities = torch.zeros((args.rollout_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.rollout_steps, args.num_envs), device=device)
    dones = torch.zeros((args.rollout_steps, args.num_envs), device=device)
    values = torch.zeros((args.rollout_steps, args.num_envs), device=device)

    next_observation = torch.from_numpy(environments.reset(args.seed)).to(device)
    next_done = torch.zeros(args.num_envs, device=device)
    global_step = 0
    start_time = time.perf_counter()

    progress = trange(1, args.ppo_updates + 1, desc="Training", unit="update")
    for iteration in progress:
        contact_force_sums = np.zeros(
            len(environments.contact_force_metric_names), dtype=np.float64
        )
        reward_metric_sums = np.zeros(len(environments.reward_metric_names), dtype=np.float64)
        reward_term_sums = np.zeros(len(environments.reward_term_names), dtype=np.float64)
        if args.anneal_learning_rate:
            fraction = 1.0 - (iteration - 1.0) / args.ppo_updates
            optimizer.param_groups[0]["lr"] = fraction * args.learning_rate

        for step in range(args.rollout_steps):
            global_step += args.num_envs
            observations[step] = next_observation
            dones[step] = next_done
            with torch.no_grad():
                action, log_probability, _, value = agent.action_and_value(next_observation)
            actions[step] = action
            log_probabilities[step] = log_probability
            values[step] = value.flatten()

            next_observation_array, reward, termination, truncation, info = environments.step(
                action.cpu().numpy()
            )
            contact_force_sums += np.sum(info["contact_force_magnitudes"], axis=0, dtype=np.float64)
            reward_metric_sums += np.sum(info["reward_metrics"], axis=0, dtype=np.float64)
            reward_term_sums += np.sum(info["reward_terms"], axis=0, dtype=np.float64)
            bootstrap_truncations(
                agent, reward, truncation, info["final_observation"], args.gamma, device
            )
            rewards[step] = torch.from_numpy(reward).to(device)
            next_done = torch.from_numpy(np.logical_or(termination, truncation)).float().to(device)
            next_observation = torch.from_numpy(next_observation_array).to(device)
            log_finished_episodes(writer, info, global_step)

        log_means(
            writer,
            "contact_forces",
            environments.contact_force_metric_names,
            contact_force_sums,
            batch_size,
            global_step,
        )
        log_means(
            writer,
            "reward_metrics",
            environments.reward_metric_names,
            reward_metric_sums,
            batch_size,
            global_step,
        )
        log_means(
            writer,
            "reward_terms",
            environments.reward_term_names,
            reward_term_sums,
            batch_size,
            global_step,
        )

        with torch.no_grad():
            next_value = agent.value(next_observation).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            last_advantage = torch.zeros(args.num_envs, device=device)
            for step in reversed(range(args.rollout_steps)):
                if step == args.rollout_steps - 1:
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
        indices = np.arange(batch_size)

        for _ in range(args.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, args.minibatch_size):
                minibatch = torch.from_numpy(indices[start : start + args.minibatch_size]).to(
                    device
                )
                _, new_log_probability, entropy, new_value = agent.action_and_value(
                    batch_observations[minibatch], batch_actions[minibatch]
                )
                ratio = (new_log_probability - batch_log_probabilities[minibatch]).exp()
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
                    value_error = (new_value - batch_returns[minibatch]).pow(2)
                    clipped_value = batch_values[minibatch] + torch.clamp(
                        new_value - batch_values[minibatch],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    clipped_value_error = (clipped_value - batch_returns[minibatch]).pow(2)
                    value_loss = 0.5 * torch.max(value_error, clipped_value_error).mean()
                else:
                    value_loss = 0.5 * (new_value - batch_returns[minibatch]).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss - args.ent_coef * entropy_loss + args.vf_coef * value_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        steps_per_second = int(global_step / (time.perf_counter() - start_time))
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("charts/steps_per_second", steps_per_second, global_step)
        writer.add_scalar("losses/policy_loss", policy_loss.item(), global_step)
        writer.add_scalar("losses/value_loss", value_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        progress.set_postfix(
            steps=f"{global_step}/{total_timesteps}", steps_per_second=steps_per_second
        )

    agent.to("cpu")
    torch.save(
        {
            "agent": agent.state_dict(),
            "environment_config": environment_config,
            "seed": args.seed,
        },
        run_path / "checkpoint.pt",
    )
    environments.close()
    writer.close()
    print(
        f"run={run_path} ppo_updates={args.ppo_updates} "
        f"steps={global_step} steps_per_second={steps_per_second}"
    )
    return run_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the pinch-and-lift policy.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("rl_config.yaml"),
    )
    parser.add_argument("--contact-response-mode", choices=CONTACT_RESPONSE_MODES)
    command_line = parser.parse_args()
    training_config, environment_config = load_config(command_line.config)
    if command_line.contact_response_mode is not None:
        environment_config["contact_response_mode"] = command_line.contact_response_mode
    train(training_config, environment_config)
