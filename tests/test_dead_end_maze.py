import unittest
from collections import deque

from src.dead_end_maze import DeadEndMazeEnv
from src.maze import ACTION_DELTAS


def find_path(environment, start, goal, allow_goal=False):
    pending = deque([start])
    previous = {start: None}
    while pending:
        cell = pending.popleft()
        if cell == goal:
            break
        for delta_row, delta_col in ACTION_DELTAS:
            neighbor = (cell[0] + delta_row, cell[1] + delta_col)
            if (0 <= neighbor[0] < environment.size
                    and 0 <= neighbor[1] < environment.size
                    and not environment.maze[neighbor[0]][neighbor[1]]
                    and (allow_goal or neighbor != environment.goal)
                    and neighbor not in previous):
                previous[neighbor] = cell
                pending.append(neighbor)
    if goal not in previous:
        return []
    path = []
    cell = goal
    while cell is not None:
        path.append(cell)
        cell = previous[cell]
    return list(reversed(path))


def action_between(start, end):
    return ACTION_DELTAS.index((end[0] - start[0], end[1] - start[1]))


class DeadEndMazeEnvironmentTests(unittest.TestCase):
    def test_local_observation_shape_is_unchanged(self):
        environment = DeadEndMazeEnv(seed=31)
        self.assertEqual(tuple(environment.reset().shape), (14,))

    def test_goal_is_terminal_and_does_not_relocate(self):
        environment = DeadEndMazeEnv(seed=37)
        environment.reset()
        path = find_path(environment, environment.position, environment.goal, allow_goal=True)
        self.assertGreater(len(path), 1)
        done = False
        for start, end in zip(path, path[1:]):
            _, reward, done = environment.step(action_between(start, end))
        self.assertTrue(done)
        self.assertEqual(environment.position, environment.goal)
        self.assertEqual(environment.first_reward_step, len(path) - 1)
        self.assertGreaterEqual(reward, 10.0)

    def test_revisiting_a_dead_end_is_counted_and_penalized(self):
        environment = DeadEndMazeEnv(seed=41)
        environment.reset()
        target_path = None
        for dead_end in sorted(environment.dead_end_cells):
            path = find_path(environment, environment.position, dead_end)
            if len(path) > 1:
                target_path = path
                break
        self.assertIsNotNone(target_path)
        path = target_path
        for start, end in zip(path, path[1:]):
            environment.step(action_between(start, end))
        self.assertEqual(environment.unique_dead_end_count, 1)
        self.assertEqual(environment.dead_end_revisits, 0)
        for start, end in zip(reversed(path), list(reversed(path))[1:]):
            environment.step(action_between(start, end))
        for start, end in zip(path, path[1:]):
            _, reward, _ = environment.step(action_between(start, end))
        self.assertEqual(environment.dead_end_revisits, 1)
        self.assertLess(reward, 0.0)
        self.assertGreater(environment.visited_cell_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
