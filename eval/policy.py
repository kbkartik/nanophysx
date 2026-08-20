import numpy as np
import torch
from torch import nn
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
    def _squashed_log_probability(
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
            log_probability = self._squashed_log_probability(distribution, action_before_tanh)
            entropy = -log_probability
        else:
            epsilon = torch.finfo(action.dtype).eps
            action_before_tanh = torch.atanh(torch.clamp(action, -1.0 + epsilon, 1.0 - epsilon))
            log_probability = self._squashed_log_probability(distribution, action_before_tanh)
            entropy_sample = distribution.rsample()
            entropy = -self._squashed_log_probability(distribution, entropy_sample)
        return action, log_probability, entropy, self.critic(observation)
