"""PPO networks, rollout collection, optimization, and checkpoint replay."""

import numpy as np
import torch
import yaml
from torch import nn, optim
from torch.distributions.normal import Normal


def layer_init(layer: nn.Linear, standard_deviation: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, standard_deviation)
    nn.init.constant_(layer.bias, 0.0)
    return layer


# PPO follows CleanRL's MIT-licensed continuous-action implementation.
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

    def deterministic_action(self, observation: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_mean(observation))

    @staticmethod
    def squashed_log_probability(
        distribution: Normal, action_before_tanh: torch.Tensor
    ) -> torch.Tensor:
        correction = 2.0 * (
            np.log(2.0) - action_before_tanh - nn.functional.softplus(-2.0 * action_before_tanh)
        )
        return (distribution.log_prob(action_before_tanh) - correction).sum(1)

    def action_and_value(
        self, observation: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(observation)
        distribution = Normal(mean, torch.exp(self.actor_log_standard_deviation.expand_as(mean)))
        if action is None:
            action_before_tanh = distribution.sample()
            action = torch.tanh(action_before_tanh)
            log_probability = self.squashed_log_probability(distribution, action_before_tanh)
            entropy = -log_probability
        else:
            epsilon = torch.finfo(action.dtype).eps
            action_before_tanh = torch.atanh(torch.clamp(action, -1.0 + epsilon, 1.0 - epsilon))
            log_probability = self.squashed_log_probability(distribution, action_before_tanh)
            entropy_sample = distribution.rsample()
            entropy = -self.squashed_log_probability(distribution, entropy_sample)
        return action, log_probability, entropy, self.critic(observation)


def load_policy(checkpoint_path):
    config = yaml.safe_load(checkpoint_path.with_name("rl_config.yaml").read_text(encoding="utf-8"))
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["agent"]
    torch.set_default_dtype(torch.float32)
    agent = Agent(weights["actor_mean.0.weight"].shape[1], weights["actor_mean.4.weight"].shape[0])
    agent.load_state_dict(weights)
    agent.eval()
    torch.set_num_threads(config["training"]["torch_num_threads"])
    return agent, config, config["training"]["seed"]


def deterministic_steps(agent, env, observation):
    """Yield deterministic transitions from an already reset environment."""
    device = next(agent.parameters()).device
    for _ in range(env.config["termination"]["episode_length_steps"]):
        with torch.inference_mode():
            inputs = torch.from_numpy(observation).unsqueeze(0).to(device)
            action = agent.deterministic_action(inputs)[0].cpu().numpy()
        transition = env.step(action)
        observation, _, terminated, truncated, _ = transition
        yield transition
        if terminated or truncated:
            break


class PPO:
    """Own rollout state, advantages, and clipped PPO updates."""

    def __init__(self, observation_size, action_size, config):
        self.config = config
        self.device = torch.device(config.device)
        self.observation_size = observation_size
        self.action_size = action_size
        self.batch_size = config.rollout_steps * config.num_envs
        self.agent = Agent(observation_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.agent.parameters(), lr=config.learning_rate, eps=1.0e-5)
        with torch.no_grad():
            self.agent.actor_log_standard_deviation.fill_(config.initial_log_std)
        shape = (config.rollout_steps, config.num_envs)
        self.observations = torch.zeros((*shape, observation_size), device=self.device)
        self.actions = torch.zeros((*shape, action_size), device=self.device)
        self.log_probabilities = torch.zeros(shape, device=self.device)
        self.rewards = torch.zeros(shape, device=self.device)
        self.dones = torch.zeros(shape, device=self.device)
        self.values = torch.zeros(shape, device=self.device)

    def reset(self, observations):
        self.next_observation = torch.from_numpy(observations).to(self.device)
        self.next_done = torch.zeros(self.config.num_envs, device=self.device)

    def collect_rollout(self, environments, iteration):
        """Collect on-policy transitions and yield step info for external logging."""
        config = self.config
        if config.anneal_learning_rate:
            fraction = 1.0 - (iteration - 1.0) / config.ppo_updates
            self.optimizer.param_groups[0]["lr"] = fraction * config.learning_rate

        for step in range(config.rollout_steps):
            self.observations[step] = self.next_observation
            self.dones[step] = self.next_done
            with torch.no_grad():
                action, log_probability, _, value = self.agent.action_and_value(
                    self.next_observation
                )
            self.actions[step] = action
            self.log_probabilities[step] = log_probability
            self.values[step] = value.flatten()

            next_observation_array, reward, termination, _, info = environments.step(
                action.cpu().numpy()
            )
            self.rewards[step] = torch.from_numpy(reward).to(self.device)
            self.next_done = torch.from_numpy(termination).float().to(self.device)
            self.next_observation = torch.from_numpy(next_observation_array).to(self.device)
            yield info

    def update(self):
        """Compute GAE and apply the PPO minibatch updates."""
        config = self.config
        with torch.no_grad():
            next_value = self.agent.value(self.next_observation).reshape(1, -1)
            advantages = torch.zeros_like(self.rewards)
            last_advantage = torch.zeros(config.num_envs, device=self.device)
            for step in reversed(range(config.rollout_steps)):
                if step == config.rollout_steps - 1:
                    next_not_terminal = 1.0 - self.next_done
                    following_value = next_value
                else:
                    next_not_terminal = 1.0 - self.dones[step + 1]
                    following_value = self.values[step + 1]
                delta = (
                    self.rewards[step]
                    + config.gamma * following_value * next_not_terminal
                    - self.values[step]
                )
                last_advantage = (
                    delta + config.gamma * config.gae_lambda * next_not_terminal * last_advantage
                )
                advantages[step] = last_advantage
            returns = advantages + self.values

        batch_observations = self.observations.reshape((-1, self.observation_size))
        batch_actions = self.actions.reshape((-1, self.action_size))
        batch_log_probabilities = self.log_probabilities.reshape(-1)
        batch_advantages = advantages.reshape(-1)
        batch_returns = returns.reshape(-1)
        batch_values = self.values.reshape(-1)
        indices = np.arange(self.batch_size)

        for _ in range(config.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, self.batch_size, config.minibatch_size):
                minibatch = torch.from_numpy(indices[start : start + config.minibatch_size]).to(
                    self.device
                )
                _, new_log_probability, entropy, new_value = self.agent.action_and_value(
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
                    * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef),
                ).mean()

                new_value = new_value.flatten()
                if config.clip_value_loss:
                    value_error = (new_value - batch_returns[minibatch]).pow(2)
                    clipped_value = batch_values[minibatch] + torch.clamp(
                        new_value - batch_values[minibatch],
                        -config.clip_coef,
                        config.clip_coef,
                    )
                    clipped_value_error = (clipped_value - batch_returns[minibatch]).pow(2)
                    value_loss = 0.5 * torch.max(value_error, clipped_value_error).mean()
                else:
                    value_loss = 0.5 * (new_value - batch_returns[minibatch]).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss - config.ent_coef * entropy_loss + config.vf_coef * value_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), config.max_grad_norm)
                self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy_loss.item(),
        }
