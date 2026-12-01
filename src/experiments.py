"""Multi-seed, multi-condition comparison for Static FC, GRU, and MetODS."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.agents import MetODSPolicy, RecurrentFCPolicy, StaticFCPolicy, sample_action
from src.dead_end_maze import DeadEndMazeEnv
from src.high_branching_maze import HighBranchingMazeEnv
from src.maze import MazeEnv


CONDITIONS: dict[str, dict[str, Any]] = {
    "local_sparse": {
        "size": 9, "horizon": 100, "observation_mode": "local", "reward_mode": "sparse",
        "hypothesis": "Reference condition: local partial observation and sparse reward.",
    },
    "local_dense": {
        "size": 9, "horizon": 100, "observation_mode": "local", "reward_mode": "dense",
        "hypothesis": "Dense distance-progress feedback may reduce the value of within-episode memory.",
    },
    "global_sparse": {
        "size": 9, "horizon": 100, "observation_mode": "global", "reward_mode": "sparse",
        "hypothesis": "Full map and position may reduce partial-observation memory demand.",
    },
    "large_maze_sparse": {
        "size": 13, "horizon": 100, "observation_mode": "local", "reward_mode": "sparse",
        "hypothesis": "Changing maze size alone tests whether a larger spatial search area favors within-episode adaptation.",
    },
    "long_horizon_sparse": {
        "size": 9, "horizon": 160, "observation_mode": "local", "reward_mode": "sparse",
        "hypothesis": "Changing horizon alone tests whether additional time to accumulate and use experience favors MetODS.",
    },
    "dead_end_memory": {
        "size": 9, "horizon": 160, "observation_mode": "local", "reward_mode": "sparse",
        "task_mode": "dead_end_memory",
        "hypothesis": "A fixed hidden goal and measurable dead-end revisits test whether within-episode memory helps avoid repeating failed exploration.",
    },
    "high_branching_memory": {
        "size": 13, "horizon": 240, "observation_mode": "local", "reward_mode": "sparse",
        "task_mode": "high_branching_memory", "min_dead_ends": 8, "max_dead_ends": 12,
        "hypothesis": "A fixed hidden goal at a dead-end and 8-12 other dead-end branches increase the amount of exploration history available for within-episode memory.",
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_policy(
    agent_name: str,
    input_size: int,
    neurons: int,
    recursion_depth: int,
    device: torch.device,
) -> nn.Module:
    if agent_name == "static_fc":
        policy: nn.Module = StaticFCPolicy(input_size=input_size)
    elif agent_name == "gru_fc":
        policy = RecurrentFCPolicy(input_size=input_size)
    elif agent_name == "metods":
        policy = MetODSPolicy(
            neuron_count=neurons,
            recursion_depth=recursion_depth,
            input_size=input_size,
        )
    else:
        raise ValueError(f"unknown agent: {agent_name}")
    return policy.to(device)


def run_episode(
    policy: nn.Module,
    condition: dict[str, Any],
    seed: int,
    device: torch.device,
    deterministic: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], dict[str, float]]:
    if condition.get("task_mode") == "dead_end_memory":
        environment = DeadEndMazeEnv(size=condition["size"], horizon=condition["horizon"], seed=seed)
    elif condition.get("task_mode") == "high_branching_memory":
        environment = HighBranchingMazeEnv(
            size=condition["size"], horizon=condition["horizon"], seed=seed,
            min_dead_ends=condition["min_dead_ends"],
            max_dead_ends=condition["max_dead_ends"],
        )
    else:
        environment = MazeEnv(seed=seed, **{
            key: condition[key]
            for key in ("size", "horizon", "observation_mode", "reward_mode")
        })
    observation = environment.reset()
    initial_goal_distance = (
        float(environment._distance_to_goal(environment.position))
        if hasattr(environment, "_distance_to_goal") else 0.0
    )
    maze_free_cells = float(len(environment.free_cells))
    state = policy.initial_state()
    log_probabilities: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    rewards: list[float] = []

    done = False
    while not done:
        logits, state = policy(observation.to(device), state)
        action, log_probability, entropy = sample_action(
            logits, deterministic=deterministic
        )
        observation, reward, done = environment.step(action)
        log_probabilities.append(log_probability)
        entropies.append(entropy)
        rewards.append(reward)

    metrics = {
        "first_reward_step": float(
            environment.first_reward_step
            if environment.first_reward_step is not None
            else environment.horizon
        ),
        "success": float(environment.first_reward_step is not None),
        "cumulative_reward": environment.total_reward,
        "dead_end_visits": float(getattr(environment, "dead_end_visits", 0)),
        "dead_end_revisits": float(getattr(environment, "dead_end_revisits", 0)),
        "unique_dead_ends": float(getattr(environment, "unique_dead_end_count", 0)),
        "total_dead_ends": float(getattr(environment, "total_dead_end_count", 0)),
        "visited_cell_ratio": float(getattr(environment, "visited_cell_ratio", 0.0)),
        "branch_coverage": float(
            environment.unique_dead_end_count / environment.total_dead_end_count
            if getattr(environment, "total_dead_end_count", 0) else 0.0
        ),
        "repeated_branch_entries": float(getattr(environment, "dead_end_revisits", 0)),
        "goal_distance": initial_goal_distance,
        "maze_free_cells": maze_free_cells,
    }
    return log_probabilities, entropies, rewards, metrics


def discounted_returns(rewards: list[float], gamma: float) -> torch.Tensor:
    returns: list[float] = []
    running_return = 0.0
    for reward in reversed(rewards):
        running_return = reward + gamma * running_return
        returns.append(running_return)
    returns.reverse()
    tensor = torch.tensor(returns, dtype=torch.float32)
    if tensor.numel() > 1:
        deviation = tensor.std(unbiased=False)
        if deviation > 1e-6:
            tensor = (tensor - tensor.mean()) / (deviation + 1e-8)
    return tensor


@torch.no_grad()
def evaluate(
    policy: nn.Module,
    condition: dict[str, Any],
    episodes: int,
    seed: int,
    device: torch.device,
    maze_rows: list[dict[str, Any]] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, float]:
    metric_names = (
        "success_rate", "first_reward_step", "cumulative_reward",
        "dead_end_visits", "dead_end_revisits", "unique_dead_ends",
        "total_dead_ends", "visited_cell_ratio", "branch_coverage",
        "repeated_branch_entries", "goal_distance", "maze_free_cells",
    )
    values: dict[str, list[float]] = {name: [] for name in metric_names}
    for episode in range(episodes):
        maze_seed = seed + episode
        _, _, _, metrics = run_episode(
            policy, condition, maze_seed, device, deterministic=True
        )
        if maze_rows is not None:
            maze_rows.append({
                **(context or {}),
                "evaluation_episode": episode,
                "maze_seed": maze_seed,
                **metrics,
            })
        values["success_rate"].append(metrics["success"])
        values["first_reward_step"].append(metrics["first_reward_step"])
        values["cumulative_reward"].append(metrics["cumulative_reward"])
        for name in metric_names[3:]:
            values[name].append(metrics[name])
    return {name: statistics.fmean(samples) for name, samples in values.items()}


def train_one(
    policy: nn.Module,
    condition: dict[str, Any],
    agent_name: str,
    seed: int,
    episodes: int,
    eval_episodes: int,
    eval_interval: int,
    learning_rate: float,
    gamma: float,
    entropy_coefficient: float,
    device: torch.device,
    curve_rows: list[dict[str, Any]],
    maze_rows: list[dict[str, Any]],
    run_dir: Path,
) -> dict[str, float]:
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    final_metrics: dict[str, float] = {}

    for episode in range(1, episodes + 1):
        episode_seed = seed * 1_000_003 + episode
        log_probs, entropies, rewards, _ = run_episode(
            policy, condition, episode_seed, device
        )
        returns = discounted_returns(rewards, gamma).to(log_probs[0].device)
        policy_loss = -(torch.stack(log_probs) * returns).mean()
        entropy_loss = -entropy_coefficient * torch.stack(entropies).mean()
        loss = policy_loss + entropy_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        if episode % eval_interval == 0 or episode == episodes:
            final_metrics = evaluate(
                policy, condition, eval_episodes,
                seed + 50_000_000 + episode * 10_000, device,
                maze_rows=maze_rows,
                context={
                    "condition": condition["name"], "agent": agent_name,
                    "training_seed": seed, "training_episode": episode,
                },
            )
            row: dict[str, Any] = {
                "condition": condition["name"], "agent": agent_name,
                "seed": seed, "episode": episode, **final_metrics,
            }
            curve_rows.append(row)
            print(
                f"[{condition['name']}][{agent_name}][seed={seed}] "
                f"episode={episode} success={final_metrics['success_rate']:.3f} "
                f"first_reward={final_metrics['first_reward_step']:.2f} "
                f"reward={final_metrics['cumulative_reward']:.2f}",
                flush=True,
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), run_dir / "model.pt")
    return final_metrics


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = (
        "success_rate", "first_reward_step", "cumulative_reward",
        "dead_end_visits", "dead_end_revisits", "unique_dead_ends",
        "total_dead_ends", "visited_cell_ratio", "branch_coverage",
        "repeated_branch_entries", "goal_distance", "maze_free_cells",
    )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in run_rows:
        groups.setdefault((str(row["condition"]), str(row["agent"])), []).append(row)

    summaries: list[dict[str, Any]] = []
    for (condition, agent), rows in sorted(groups.items()):
        summary: dict[str, Any] = {
            "condition": condition, "agent": agent, "seed_count": len(rows)
        }
        for metric in metrics:
            samples = [float(row[metric]) for row in rows]
            summary[f"{metric}_mean"] = statistics.fmean(samples)
            summary[f"{metric}_std"] = statistics.stdev(samples) if len(samples) > 1 else 0.0
        summaries.append(summary)
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare memory architectures across controlled maze conditions."
    )
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--agents", default="static_fc,gru_fc,metods")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--neurons", type=int, default=32)
    parser.add_argument("--recursion-depth", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results/condition_study"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    condition_names = [value.strip() for value in args.conditions.split(",") if value.strip()]
    agent_names = [value.strip() for value in args.agents.split(",") if value.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("training seeds must be unique")
    if args.episodes < 1 or args.eval_episodes < 1 or args.eval_interval < 1:
        raise ValueError("episode counts and evaluation interval must be positive")
    if args.learning_rate <= 0.0 or args.entropy_coefficient < 0.0:
        raise ValueError("learning rate must be positive and entropy coefficient non-negative")
    for name in condition_names:
        if name not in CONDITIONS:
            raise ValueError(f"unknown condition: {name}")
    for name in agent_names:
        if name not in ("static_fc", "gru_fc", "metods"):
            raise ValueError(f"unknown agent: {name}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "torch_version": torch.__version__,
        "seeds": seeds,
        "episodes": args.episodes,
        "evaluation_episodes": args.eval_episodes,
        "evaluation_interval": args.eval_interval,
        "agents": agent_names,
        "conditions": {
            name: CONDITIONS[name] for name in condition_names
        },
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "gamma": args.gamma,
            "entropy_coefficient": args.entropy_coefficient,
            "metods_neurons": args.neurons,
            "metods_recursion_depth": args.recursion_depth,
        },
        "interpretation": (
            "A condition favors MetODS only if its advantage over both static_fc "
            "and gru_fc is repeatable across training seeds. Compare learning curves "
            "and variability as well as final means."
        ),
    }
    (args.output_dir / "experiment.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    run_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    maze_rows: list[dict[str, Any]] = []
    total_runs = len(seeds) * len(condition_names) * len(agent_names)
    completed_runs = 0

    for condition_name in condition_names:
        condition = dict(CONDITIONS[condition_name])
        condition["name"] = condition_name
        for seed in seeds:
            for agent_name in agent_names:
                set_seed(seed)
                input_size = (
                    condition["size"] * condition["size"] * 2 + 5
                    if condition["observation_mode"] == "global" else 14
                )
                policy = make_policy(
                    agent_name, input_size, args.neurons,
                    args.recursion_depth, device
                )
                parameter_count = sum(
                    parameter.numel() for parameter in policy.parameters()
                )
                run_dir = (
                    args.output_dir / condition_name / agent_name / f"seed_{seed}"
                )
                metrics = train_one(
                    policy, condition, agent_name, seed,
                    args.episodes, args.eval_episodes, args.eval_interval,
                    args.learning_rate, args.gamma, args.entropy_coefficient,
                    device, curve_rows, maze_rows, run_dir,
                )
                run_rows.append({
                    "condition": condition_name,
                    "agent": agent_name,
                    "seed": seed,
                    "parameter_count": parameter_count,
                    **metrics,
                })
                completed_runs += 1
                # Persist progress after every completed run so interrupted studies
                # still retain completed runs and all learning-curve checkpoints.
                write_csv(
                    args.output_dir / "runs.csv",
                    run_rows,
                    ["condition", "agent", "seed", "parameter_count",
                     "success_rate", "first_reward_step", "cumulative_reward",
         "dead_end_visits", "dead_end_revisits", "unique_dead_ends",
         "total_dead_ends", "visited_cell_ratio", "branch_coverage",
                     "repeated_branch_entries", "goal_distance", "maze_free_cells"],
                )
                write_csv(
                    args.output_dir / "summary.csv",
                    summarize(run_rows),
                    ["condition", "agent", "seed_count",
                     "success_rate_mean", "success_rate_std",
                     "first_reward_step_mean", "first_reward_step_std",
                     "cumulative_reward_mean", "cumulative_reward_std",
         "dead_end_visits_mean", "dead_end_visits_std",
         "dead_end_revisits_mean", "dead_end_revisits_std",
         "unique_dead_ends_mean", "unique_dead_ends_std",
         "total_dead_ends_mean", "total_dead_ends_std",
         "visited_cell_ratio_mean", "visited_cell_ratio_std",
         "branch_coverage_mean", "branch_coverage_std",
         "repeated_branch_entries_mean", "repeated_branch_entries_std",
         "goal_distance_mean", "goal_distance_std",
         "maze_free_cells_mean", "maze_free_cells_std"],
                )
                write_csv(
                    args.output_dir / "evaluation_mazes.csv",
                    maze_rows,
                    ["condition", "agent", "training_seed", "training_episode",
                     "evaluation_episode", "maze_seed", "success", "first_reward_step",
                     "cumulative_reward", "dead_end_visits", "dead_end_revisits",
                     "unique_dead_ends", "total_dead_ends", "visited_cell_ratio",
                     "branch_coverage", "repeated_branch_entries", "goal_distance",
                     "maze_free_cells"],
                )
                write_csv(
                    args.output_dir / "learning_curves.csv",
                    curve_rows,
                    ["condition", "agent", "seed", "episode",
                     "success_rate", "first_reward_step", "cumulative_reward",
         "dead_end_visits", "dead_end_revisits", "unique_dead_ends",
         "total_dead_ends", "visited_cell_ratio", "branch_coverage",
                     "repeated_branch_entries", "goal_distance", "maze_free_cells"],
                )
                print(f"completed_runs={completed_runs}/{total_runs}", flush=True)

    write_csv(
        args.output_dir / "runs.csv",
        run_rows,
        ["condition", "agent", "seed", "parameter_count",
         "success_rate", "first_reward_step", "cumulative_reward",
         "dead_end_visits", "dead_end_revisits", "unique_dead_ends",
         "total_dead_ends", "visited_cell_ratio", "branch_coverage",
                     "repeated_branch_entries", "goal_distance", "maze_free_cells"],
    )
    write_csv(
        args.output_dir / "summary.csv",
        summarize(run_rows),
        ["condition", "agent", "seed_count",
         "success_rate_mean", "success_rate_std",
         "first_reward_step_mean", "first_reward_step_std",
         "cumulative_reward_mean", "cumulative_reward_std",
         "dead_end_visits_mean", "dead_end_visits_std",
         "dead_end_revisits_mean", "dead_end_revisits_std",
         "unique_dead_ends_mean", "unique_dead_ends_std",
         "total_dead_ends_mean", "total_dead_ends_std",
         "visited_cell_ratio_mean", "visited_cell_ratio_std",
         "branch_coverage_mean", "branch_coverage_std",
         "repeated_branch_entries_mean", "repeated_branch_entries_std",
         "goal_distance_mean", "goal_distance_std",
         "maze_free_cells_mean", "maze_free_cells_std"],
    )

    # Positive deltas consistently mean that MetODS is better.
    by_run: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for row in run_rows:
        by_run.setdefault((str(row["condition"]), int(row["seed"])), {})[
            str(row["agent"])
        ] = row
    advantage_rows: list[dict[str, Any]] = []
    for condition_name in condition_names:
        for baseline_name in ("static_fc", "gru_fc"):
            if "metods" not in agent_names or baseline_name not in agent_names:
                continue
            deltas: dict[str, list[float]] = {
                "success_rate_delta": [],
                "first_reward_step_delta": [],
                "cumulative_reward_delta": [],
                "dead_end_revisits_delta": [],
                "branch_coverage_delta": [],
                "repeated_branch_entries_delta": [],
            }
            for seed in seeds:
                pair = by_run.get((condition_name, seed), {})
                if "metods" not in pair or baseline_name not in pair:
                    continue
                metods_result = pair["metods"]
                baseline_result = pair[baseline_name]
                deltas["success_rate_delta"].append(
                    float(metods_result["success_rate"]) - float(baseline_result["success_rate"])
                )
                deltas["first_reward_step_delta"].append(
                    float(baseline_result["first_reward_step"]) - float(metods_result["first_reward_step"])
                )
                deltas["cumulative_reward_delta"].append(
                    float(metods_result["cumulative_reward"]) - float(baseline_result["cumulative_reward"])
                )
                # Positive revisit deltas mean MetODS revisited fewer dead ends.
                deltas["dead_end_revisits_delta"].append(
                    float(baseline_result["dead_end_revisits"]) - float(metods_result["dead_end_revisits"])
                )
                deltas["branch_coverage_delta"].append(
                    float(metods_result["branch_coverage"]) - float(baseline_result["branch_coverage"])
                )
                deltas["repeated_branch_entries_delta"].append(
                    float(baseline_result["repeated_branch_entries"]) - float(metods_result["repeated_branch_entries"])
                )
            row: dict[str, Any] = {
                "condition": condition_name,
                "comparison": f"metods_vs_{baseline_name}",
                "seed_count": len(deltas["success_rate_delta"]),
            }
            for metric_name, samples in deltas.items():
                row[f"{metric_name}_mean"] = statistics.fmean(samples) if samples else 0.0
                row[f"{metric_name}_std"] = (
                    statistics.stdev(samples) if len(samples) > 1 else 0.0
                )
            advantage_rows.append(row)
    write_csv(
        args.output_dir / "advantages.csv",
        advantage_rows,
        ["condition", "comparison", "seed_count",
         "success_rate_delta_mean", "success_rate_delta_std",
         "first_reward_step_delta_mean", "first_reward_step_delta_std",
         "cumulative_reward_delta_mean", "cumulative_reward_delta_std",
         "dead_end_revisits_delta_mean", "dead_end_revisits_delta_std",
         "branch_coverage_delta_mean", "branch_coverage_delta_std",
         "repeated_branch_entries_delta_mean", "repeated_branch_entries_delta_std"],
    )

    write_csv(
        args.output_dir / "evaluation_mazes.csv",
        maze_rows,
        ["condition", "agent", "training_seed", "training_episode",
         "evaluation_episode", "maze_seed", "success", "first_reward_step",
         "cumulative_reward", "dead_end_visits", "dead_end_revisits",
         "unique_dead_ends", "total_dead_ends", "visited_cell_ratio",
         "branch_coverage", "repeated_branch_entries", "goal_distance",
         "maze_free_cells"],
    )
    write_csv(
        args.output_dir / "learning_curves.csv",
        curve_rows,
        ["condition", "agent", "seed", "episode",
         "success_rate", "first_reward_step", "cumulative_reward",
         "dead_end_visits", "dead_end_revisits", "unique_dead_ends",
         "total_dead_ends", "visited_cell_ratio", "branch_coverage",
                     "repeated_branch_entries", "goal_distance", "maze_free_cells"],
    )
    print(f"results_saved={args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
