import unittest

from src.maze import MazeEnv


class MazeEnvironmentTests(unittest.TestCase):
    def test_observation_shape_and_range(self) -> None:
        environment = MazeEnv(seed=7)
        observation = environment.reset()
        self.assertEqual(tuple(observation.shape), (14,))
        self.assertTrue(bool(((observation >= 0.0) & (observation <= 1.0)).all()))

    def test_global_observation_contains_map_and_position(self) -> None:
        environment = MazeEnv(size=9, observation_mode="global", seed=17)
        observation = environment.reset()
        self.assertEqual(tuple(observation.shape), (9 * 9 * 2 + 5,))
        position_offset = 9 * 9
        self.assertEqual(float(observation[position_offset:position_offset + 81].sum()), 1.0)

    def test_dense_reward_is_finite(self) -> None:
        environment = MazeEnv(reward_mode="dense", seed=19)
        environment.reset()
        _, reward, _ = environment.step(0)
        self.assertTrue(-10.0 <= reward <= 10.0)

    def test_generated_maze_has_connected_free_cells(self) -> None:
        environment = MazeEnv(seed=11)
        environment.reset()
        start = environment.free_cells[0]
        pending = [start]
        visited = {start}
        while pending:
            row, col = pending.pop()
            for next_cell in (
                (row - 1, col), (row + 1, col),
                (row, col - 1), (row, col + 1),
            ):
                next_row, next_col = next_cell
                if (
                    0 <= next_row < environment.size
                    and 0 <= next_col < environment.size
                    and not environment.maze[next_row][next_col]
                    and next_cell not in visited
                ):
                    visited.add(next_cell)
                    pending.append(next_cell)
        self.assertEqual(visited, set(environment.free_cells))

    def test_episode_ends_at_horizon(self) -> None:
        environment = MazeEnv(horizon=3, seed=13)
        environment.reset()
        done = False
        while not done:
            _, _, done = environment.step(0)
        self.assertEqual(environment.steps, 3)


if __name__ == "__main__":
    unittest.main()
