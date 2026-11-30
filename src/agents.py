"""Static, recurrent, and MetODS policy networks."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

OBSERVATION_SIZE = 14
ACTION_COUNT = 4


class StaticFCPolicy(nn.Module):
    """Memoryless multilayer perceptron policy."""

    def __init__(self, input_size: int = OBSERVATION_SIZE, hidden_size: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, ACTION_COUNT),
        )

    def initial_state(self) -> None:
        return None

    def forward(
        self,
        observation: torch.Tensor,
        state: None = None,
    ) -> tuple[torch.Tensor, None]:
        return self.network(observation), None


class RecurrentFCPolicy(nn.Module):
    """GRU baseline that controls for generic persistent neural memory."""

    def __init__(self, input_size: int = OBSERVATION_SIZE, hidden_size: int = 64) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.recurrent = nn.GRUCell(hidden_size, hidden_size)
        self.readout = nn.Linear(hidden_size, ACTION_COUNT)

    def initial_state(self) -> torch.Tensor:
        return next(self.parameters()).new_zeros(self.hidden_size)

    def forward(
        self,
        observation: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = torch.tanh(self.input_layer(observation))
        next_state = self.recurrent(embedded, state)
        return self.readout(next_state), next_state


class MetODSPolicy(nn.Module):
    """Single dynamic synaptic layer following the MetODS recursive rule."""

    def __init__(
        self,
        neuron_count: int = 32,
        recursion_depth: int = 2,
        input_size: int = OBSERVATION_SIZE,
    ) -> None:
        super().__init__()
        if neuron_count < 4:
            raise ValueError("neuron_count must be at least 4")
        if recursion_depth < 1:
            raise ValueError("recursion_depth must be positive")

        self.neuron_count = neuron_count
        self.recursion_depth = recursion_depth
        self.embedding = nn.Linear(input_size, neuron_count)
        self.readout = nn.Linear(neuron_count, ACTION_COUNT)
        self.plasticity = nn.Parameter(torch.empty(neuron_count, neuron_count))
        nn.init.normal_(self.plasticity, mean=0.0, std=0.01)

        self.kappa = nn.Parameter(torch.zeros(recursion_depth, recursion_depth + 1))
        self.beta = nn.Parameter(torch.zeros(recursion_depth, recursion_depth + 1))
        with torch.no_grad():
            for step in range(recursion_depth):
                self.kappa[step, 0] = 1.0
                self.kappa[step, step + 1] = 0.1
                self.beta[step, step] = 1.0
                self.beta[step, step + 1] = 0.01

    def initial_state(self) -> torch.Tensor:
        return self.plasticity.new_zeros(self.neuron_count, self.neuron_count)

    def forward(
        self,
        observation: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        activations: list[torch.Tensor] = [torch.tanh(self.embedding(observation))]
        synapses: list[torch.Tensor] = [state]

        for step in range(self.recursion_depth):
            read_value = torch.tanh(synapses[step] @ activations[step])
            next_activation = read_value * self.kappa[step, step + 1]
            for previous in range(step + 1):
                next_activation = (
                    next_activation + self.kappa[step, previous] * activations[previous]
                )

            write_value = self.plasticity * torch.outer(
                activations[step], activations[step]
            )
            next_synapses = self.beta[step, step + 1] * write_value
            for previous in range(step + 1):
                next_synapses = (
                    next_synapses + self.beta[step, previous] * synapses[previous]
                )

            activations.append(next_activation)
            synapses.append(next_synapses)

        return self.readout(activations[-1]), synapses[-1]


def sample_action(
    logits: torch.Tensor,
    deterministic: bool = False,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    distribution = Categorical(logits=logits)
    action_tensor = torch.argmax(logits) if deterministic else distribution.sample()
    return (
        int(action_tensor.item()),
        distribution.log_prob(action_tensor),
        distribution.entropy(),
    )
