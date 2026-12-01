"""High-branching partially observable maze for exploration-memory experiments."""

from __future__ import annotations

from collections import deque

from src.dead_end_maze import DeadEndMazeEnv
from src.maze import ACTION_DELTAS, MazeEnv


class HighBranchingMazeEnv(DeadEndMazeEnv):
    """Maze with a hidden goal at a dead-end and a controlled branch count.

    Each non-goal dead-end endpoint represents one unexplored branch. The
    policy receives the unchanged 14-value local observation; branch identity,
    maze coordinates, and branch counts remain environment-only information.
    """

    def __init__(
        self,
        size: int = 13,
        horizon: int = 240,
        seed: int | None = None,
        min_dead_ends: int = 8,
        max_dead_ends: int = 12,
        generation_attempts: int = 512,
    ) -> None:
        if min_dead_ends < 1 or max_dead_ends < min_dead_ends:
            raise ValueError("dead-end bounds must satisfy 1 <= min <= max")
        if generation_attempts < 1:
            raise ValueError("generation_attempts must be positive")
        self.min_dead_ends = min_dead_ends
        self.max_dead_ends = max_dead_ends
        self.generation_attempts = generation_attempts
        super().__init__(size=size, horizon=horizon, seed=seed)

    def _generate_maze(self) -> None:
        for _ in range(self.generation_attempts):
            MazeEnv._generate_maze(self)
            dead_end_count = sum(
                1 for cell in self.free_cells if self._degree(self.maze, cell) == 1
            )
            # One leaf is reserved for the hidden goal.
            if self.min_dead_ends + 1 <= dead_end_count <= self.max_dead_ends + 1:
                return
        raise RuntimeError(
            f"could not generate {self.min_dead_ends}-{self.max_dead_ends} "
            f"non-goal dead ends in {self.generation_attempts} attempts"
        )

    @property
    def branch_coverage(self) -> float:
        if not self.dead_end_cells:
            return 0.0
        return self.unique_dead_end_count / len(self.dead_end_cells)

    @property
    def repeated_branch_entries(self) -> int:
        return self.dead_end_revisits

    @property
    def goal_distance(self) -> int:
        pending = deque([(self.position, 0)])
        visited = {self.position}
        while pending:
            cell, distance = pending.popleft()
            if cell == self.goal:
                return distance
            for delta_row, delta_col in ACTION_DELTAS:
                neighbor = (cell[0] + delta_row, cell[1] + delta_col)
                if (
                    0 <= neighbor[0] < self.size
                    and 0 <= neighbor[1] < self.size
                    and not self.maze[neighbor[0]][neighbor[1]]
                    and neighbor not in visited
                ):
                    visited.add(neighbor)
                    pending.append((neighbor, distance + 1))
        raise RuntimeError("generated maze contains an unreachable goal")

    def reset(self):
        observation = super().reset()
        goal_candidates = [
            cell for cell in self.free_cells
            if self._degree(self.maze, cell) == 1
        ]
        self.goal = self._rng.choice(goal_candidates)
        self.dead_end_cells = set(goal_candidates)
        self.dead_end_cells.remove(self.goal)
        self.visited_dead_end_cells = set()
        self.dead_end_visits = 0
        self.dead_end_revisits = 0
        self.unique_dead_end_count = 0
        self.visited_cells = {self.position}
        return self.observe()
