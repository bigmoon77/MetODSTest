"""Train and evaluate static FC and MetODS maze policies."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn

from src.agents import MetODSPolicy, StaticFCPolicy, sample_action
from src.maze import MazeEnv


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discounted_returns(rewards: list[float], gamma: float) -> torch.Tensor:
    values: list[float] = []
    running_return = 0.0
    for reward in reversed(rewards):
        running_return = reward + gamma * running_return
        values.append(running_return)
    values.reverse()
    returns = torch.tensor(values, dtype=torch.float32)
    if returns.numel() > 1:
        standard_deviation = returns.std(unbiased=False)
        if standard_deviation > 1e-6:
            returns = (returns - returns.mean()) / (standard_deviation + 1e-8)
    return returns


def run_episode(
    policy: nn.Module,
    seed: int,
    deterministic: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], dict[str, float]]:
    environment = MazeEnv(seed=seed)
    observation = environment.reset()
    device = next(policy.parameters()).device
    state = policy.initial_state()
    log_probabilities: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    rewards: list[float] = []

    done = False
    while not done:
        logits, state = policy(observation.to(device), state)
        action, log_probability, entropy = sample_action(
            logits,
            deterministic=deterministic,
        )
        observation, reward, done = environment.step(action)
        log_probabilities.append(log_probability)
        entropies.append(entropy)
        rewards.append(reward)

    first_reward = (
        float(environment.first_reward_step)
        if environment.first_reward_step is not None
        else float(environment.horizon)
    )
    metrics = {
        "first_reward_step": first_reward,
        "success": float(environment.first_reward_step is not None),
        "cumulative_reward": environment.total_reward,
    }
    return log_probabilities, entropies, rewards, metrics


def train_policy(
    policy: nn.Module,
    episodes: int,
    seed: int,
    learning_rate: float,
    gamma: float,
    entropy_coefficient: float,
    output_dir: Path,
    agent_name: str,
    eval_episodes: int,
    eval_interval: int,
) -> list[dict[str, float]]:
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    history: list[dict[str, float]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for episode in range(1, episodes + 1):
        episode_seed = seed * 1_000_003 + episode
        log_probabilities, entropies, rewards, _ = run_episode(
            policy,
            seed=episode_seed,
        )
        returns = discounted_returns(rewards, gamma).to(
            log_probabilities[0].device
        )
        log_probability_tensor = torch.stack(log_probabilities)
        entropy_tensor = torch.stack(entropies)
        policy_loss = -(log_probability_tensor * returns).mean()
        entropy_loss = -entropy_coefficient * entropy_tensor.mean()
        loss = policy_loss + entropy_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        if episode % eval_interval == 0 or episode == episodes:
            metrics = evaluate(
                policy,
                episodes=eval_episodes,
                seed=seed + 50_000_000 + episode,
            )
            row = {"episode": float(episode), **metrics}
            history.append(row)
            print(
                f"[{agent_name}] episode={episode} "
                f"success={metrics['success_rate']:.3f} "
                f"first_reward={metrics['first_reward_step']:.2f} "
                f"reward={metrics['cumulative_reward']:.2f}",
                flush=True,
            )

    with (output_dir / f"{agent_name}_evaluation.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "episode",
                "success_rate",
                "first_reward_step",
                "cumulative_reward",
            ],
        )
        writer.writeheader()
        writer.writerows(history)

    torch.save(policy.state_dict(), output_dir / f"{agent_name}.pt")
    return history


@torch.no_grad()
def evaluate(
    policy: nn.Module,
    episodes: int,
    seed: int,
) -> dict[str, float]:
    if episodes < 1:
        raise ValueError("episodes must be positive")

    first_rewards: list[float] = []
    successes: list[float] = []
    cumulative_rewards: list[float] = []

    for episode in range(episodes):
        _, _, _, metrics = run_episode(
            policy,
            seed=seed + episode,
            deterministic=True,
        )
        first_rewards.append(metrics["first_reward_step"])
        successes.append(metrics["success"])
        cumulative_rewards.append(metrics["cumulative_reward"])

    return {
        "success_rate": sum(successes) / episodes,
        "first_reward_step": sum(first_rewards) / episodes,
        "cumulative_reward": sum(cumulative_rewards) / episodes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=("both", "static", "metods"), default="both")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--neurons", type=int, default=32)
    parser.add_argument("--recursion-depth", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.episodes < 1 or arguments.eval_episodes < 1:
        raise ValueError("episode counts must be positive")
    if arguments.eval_interval < 1:
        raise ValueError("eval interval must be positive")
    if arguments.entropy_coefficient < 0.0:
        raise ValueError("entropy coefficient must be non-negative")

    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = (
        torch.device("cuda")
        if arguments.device == "cuda"
        or (arguments.device == "auto" and torch.cuda.is_available())
        else torch.device("cpu")
    )
    print(f"device={device}", flush=True)

    if arguments.agent in ("both", "static"):
        set_seed(arguments.seed)
        static_policy = StaticFCPolicy().to(device)
        train_policy(
            static_policy,
            episodes=arguments.episodes,
            seed=arguments.seed,
            learning_rate=arguments.learning_rate,
            gamma=arguments.gamma,
            entropy_coefficient=arguments.entropy_coefficient,
            output_dir=arguments.output_dir,
            agent_name="static_fc",
            eval_episodes=arguments.eval_episodes,
            eval_interval=arguments.eval_interval,
        )

    if arguments.agent in ("both", "metods"):
        set_seed(arguments.seed)
        metods_policy = MetODSPolicy(
            neuron_count=arguments.neurons,
            recursion_depth=arguments.recursion_depth,
        ).to(device)
        train_policy(
            metods_policy,
            episodes=arguments.episodes,
            seed=arguments.seed,
            learning_rate=arguments.learning_rate,
            gamma=arguments.gamma,
            entropy_coefficient=arguments.entropy_coefficient,
            output_dir=arguments.output_dir,
            agent_name="metods",
            eval_episodes=arguments.eval_episodes,
            eval_interval=arguments.eval_interval,
        )


if __name__ == "__main__":
    main()
