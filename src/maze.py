"""Partially observable sparse-reward maze environment."""

from __future__ import annotations

from collections.abc import Iterable
import random

import torch


ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


class MazeEnv:
    """Random connected maze with a local 3x3 wall observation."""

    def __init__(
        self,
        size: int = 9,
        horizon: int = 100,
        seed: int | None = None,
    ) -> None:
        if size < 5:
            raise ValueError("size must be at least 5")
        if horizon < 1:
            raise ValueError("horizon must be positive")

        self.size = size
        self.horizon = horizon
        self._rng = random.Random(seed)
        self.maze: list[list[bool]] = []
        self.free_cells: list[tuple[int, int]] = []
        self.position = (0, 0)
        self.goal = (0, 0)
        self.previous_action = -1
        self.previous_reward = 0.0
        self.steps = 0
        self.total_reward = 0.0
        self.first_reward_step: int | None = None

    def _generate_maze(self) -> None:
        """Carve a connected maze using randomized depth-first search."""
        self.maze = [[True for _ in range(self.size)] for _ in range(self.size)]
        start = (1, 1)
        stack = [start]
        visited = {start}
        self.maze[start[0]][start[1]] = False

        while stack:
            row, col = stack[-1]
            neighbors: list[tuple[int, int]] = []
            for delta_row, delta_col in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                next_row = row + delta_row
                next_col = col + delta_col
                if (
                    1 <= next_row < self.size - 1
                    and 1 <= next_col < self.size - 1
                    and (next_row, next_col) not in visited
                ):
                    neighbors.append((next_row, next_col))

            if not neighbors:
                stack.pop()
                continue

            next_row, next_col = self._rng.choice(neighbors)
            middle_row = (row + next_row) // 2
            middle_col = (col + next_col) // 2
            self.maze[middle_row][middle_col] = False
            self.maze[next_row][next_col] = False
            visited.add((next_row, next_col))
            stack.append((next_row, next_col))

        # A small number of extra openings create alternative routes.
        for row in range(1, self.size - 1):
            for col in range(1, self.size - 1):
                if self.maze[row][col] and self._rng.random() < 0.035:
                    horizontal = (
                        col > 1
                        and col < self.size - 2
                        and not self.maze[row][col - 1]
                        and not self.maze[row][col + 1]
                    )
                    vertical = (
                        row > 1
                        and row < self.size - 2
                        and not self.maze[row - 1][col]
                        and not self.maze[row + 1][col]
                    )
                    if horizontal or vertical:
                        self.maze[row][col] = False

        self.free_cells = [
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if not self.maze[row][col]
        ]

    def reset(self) -> torch.Tensor:
        self._generate_maze()
        self.goal = self._rng.choice(self.free_cells)
        self.position = self._rng.choice(
            [cell for cell in self.free_cells if cell != self.goal]
        )
        self.previous_action = -1
        self.previous_reward = 0.0
        self.steps = 0
        self.total_reward = 0.0
        self.first_reward_step = None
        return self.observe()

    def observe(self) -> torch.Tensor:
        """Return 3x3 wall occupancy, previous action, and previous reward."""
        row, col = self.position
        values: list[float] = []

        for delta_row in (-1, 0, 1):
            for delta_col in (-1, 0, 1):
                sample_row = row + delta_row
                sample_col = col + delta_col
                out_of_bounds = not (
                    0 <= sample_row < self.size and 0 <= sample_col < self.size
                )
                is_wall = out_of_bounds or self.maze[sample_row][sample_col]
                values.append(float(is_wall))

        values.extend(
            float(self.previous_action == action) for action in range(4)
        )
        values.append(self.previous_reward / 10.0)
        return torch.tensor(values, dtype=torch.float32)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool]:
        if action < 0 or action >= len(ACTION_DELTAS):
            raise ValueError("action must be in [0, 3]")

        delta_row, delta_col = ACTION_DELTAS[action]
        next_row = self.position[0] + delta_row
        next_col = self.position[1] + delta_col
        reward = 0.0

        if (
            0 <= next_row < self.size
            and 0 <= next_col < self.size
            and not self.maze[next_row][next_col]
        ):
            self.position = (next_row, next_col)

        self.steps += 1
        if self.position == self.goal:
            reward = 10.0
            if self.first_reward_step is None:
                self.first_reward_step = self.steps
            candidates = [cell for cell in self.free_cells if cell != self.goal]
            self.position = self._rng.choice(candidates)

        self.previous_action = action
        self.previous_reward = reward
        self.total_reward += reward
        done = self.steps >= self.horizon
        return self.observe(), reward, done

    def render_ascii(self) -> str:
        """Render the current maze for debugging; not used as policy input."""
        lines: list[str] = []
        for row in range(self.size):
            line = []
            for col in range(self.size):
                cell = (row, col)
                if cell == self.position:
                    line.append("A")
                elif cell == self.goal:
                    line.append("G")
                else:
                    line.append("#" if self.maze[row][col] else ".")
            lines.append("".join(line))
        return "\n".join(lines)
