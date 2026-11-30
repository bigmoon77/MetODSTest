"""Partially observable maze task for testing dead-end exploration memory."""

from __future__ import annotations

import torch

from src.maze import ACTION_DELTAS, MazeEnv


class DeadEndMazeEnv(MazeEnv):
    """Maze with a fixed hidden goal and measurable dead-end revisitation."""

    def __init__(self, size: int = 9, horizon: int = 160, seed: int | None = None) -> None:
        super().__init__(size=size, horizon=horizon, seed=seed,
                         observation_mode="local", reward_mode="sparse")
        self.dead_end_cells: set[tuple[int, int]] = set()
        self.visited_dead_end_cells: set[tuple[int, int]] = set()
        self.visited_cells: set[tuple[int, int]] = set()
        self.dead_end_visits = 0
        self.dead_end_revisits = 0
        self.unique_dead_end_count = 0

    @staticmethod
    def _degree(maze: list[list[bool]], cell: tuple[int, int]) -> int:
        row, col = cell
        return sum(
            1 for delta_row, delta_col in ACTION_DELTAS
            if (0 <= row + delta_row < len(maze)
                and 0 <= col + delta_col < len(maze)
                and not maze[row + delta_row][col + delta_col])
        )

    @property
    def total_dead_end_count(self) -> int:
        return len(self.dead_end_cells)

    @property
    def visited_cell_ratio(self) -> float:
        return len(self.visited_cells) / len(self.free_cells) if self.free_cells else 0.0

    def reset(self) -> torch.Tensor:
        super().reset()
        self.dead_end_cells = {
            cell for cell in self.free_cells
            if cell != self.goal and self._degree(self.maze, cell) == 1
        }
        start_candidates = [
            cell for cell in self.free_cells
            if cell != self.goal and self._degree(self.maze, cell) >= 2
        ]
        if start_candidates:
            self.position = self._rng.choice(start_candidates)
        self.previous_action = -1
        self.previous_reward = 0.0
        self.steps = 0
        self.total_reward = 0.0
        self.first_reward_step = None
        self.visited_dead_end_cells = set()
        self.visited_cells = {self.position}
        self.dead_end_visits = 0
        self.dead_end_revisits = 0
        self.unique_dead_end_count = 0
        return self.observe()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool]:
        if action < 0 or action >= len(ACTION_DELTAS):
            raise ValueError("action must be in [0, 3]")
        old_position = self.position
        delta_row, delta_col = ACTION_DELTAS[action]
        next_position = (old_position[0] + delta_row, old_position[1] + delta_col)
        if (0 <= next_position[0] < self.size
                and 0 <= next_position[1] < self.size
                and not self.maze[next_position[0]][next_position[1]]):
            self.position = next_position
        self.steps += 1
        reward = 0.0
        if self.position != old_position:
            self.visited_cells.add(self.position)
            if self.position in self.dead_end_cells:
                self.dead_end_visits += 1
                if self.position in self.visited_dead_end_cells:
                    self.dead_end_revisits += 1
                    reward -= 0.5
                else:
                    self.visited_dead_end_cells.add(self.position)
                    self.unique_dead_end_count += 1
        success = self.position == self.goal
        if success:
            reward += 10.0
            if self.first_reward_step is None:
                self.first_reward_step = self.steps
        self.previous_action = action
        self.previous_reward = reward
        self.total_reward += reward
        done = success or self.steps >= self.horizon
        return self.observe(), reward, done
