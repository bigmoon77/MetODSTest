import unittest

import torch

from src.high_branching_maze import HighBranchingMazeEnv


class HighBranchingMazeEnvironmentTests(unittest.TestCase):
    def make_environment(self, seed=101):
        environment = HighBranchingMazeEnv(seed=seed)
        observation = environment.reset()
        return environment, observation

    def test_generates_requested_non_goal_dead_end_count(self):
        for seed in range(10):
            environment, _ = self.make_environment(seed)
            self.assertGreaterEqual(environment.total_dead_end_count, 8)
            self.assertLessEqual(environment.total_dead_end_count, 12)
            self.assertEqual(environment._degree(environment.maze, environment.goal), 1)

    def test_maze_is_connected_and_goal_is_reachable(self):
        environment, _ = self.make_environment(113)
        pending = [environment.position]
        visited = {environment.position}
        while pending:
            row, col = pending.pop()
            for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (row + delta_row, col + delta_col)
                if (
                    0 <= neighbor[0] < environment.size
                    and 0 <= neighbor[1] < environment.size
                    and not environment.maze[neighbor[0]][neighbor[1]]
                    and neighbor not in visited
                ):
                    visited.add(neighbor)
                    pending.append(neighbor)
        self.assertEqual(visited, set(environment.free_cells))
        self.assertGreater(environment.goal_distance, 0)

    def test_observation_is_local_and_does_not_encode_goal_or_branch_count(self):
        environment, observation = self.make_environment(127)
        self.assertEqual(tuple(observation.shape), (14,))
        self.assertIsInstance(observation, torch.Tensor)
        self.assertNotIn(environment.goal, environment.dead_end_cells)
        self.assertEqual(environment.unique_dead_end_count, 0)

    def test_same_seed_produces_same_maze_and_hidden_goal(self):
        first, first_observation = self.make_environment(131)
        second, second_observation = self.make_environment(131)
        self.assertEqual(first.maze, second.maze)
        self.assertEqual(first.goal, second.goal)
        self.assertEqual(first.position, second.position)
        self.assertTrue(torch.equal(first_observation, second_observation))

    def test_branch_metrics_are_well_defined(self):
        environment, _ = self.make_environment(137)
        self.assertEqual(environment.branch_coverage, 0.0)
        self.assertEqual(environment.repeated_branch_entries, 0)
        self.assertGreaterEqual(environment.total_dead_end_count, 8)


if __name__ == "__main__":
    unittest.main()
