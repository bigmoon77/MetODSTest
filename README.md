# MetODS Maze Experiment

A research sandbox for discovering **which task conditions favor MetODS-style self-modifying networks**, and recording the conditions under which that advantage appears.

The experiment compares three policies:

- **Static FC**: memoryless feed-forward baseline.
- **GRU-FC**: recurrent baseline with ordinary hidden-state memory. This controls for the general benefit of recurrence.
- **MetODS**: policy with an episode-persistent, dynamically updated synaptic matrix.

The GRU comparison is important: if MetODS beats Static FC but not GRU-FC, the result supports the value of memory in general, not a unique advantage of MetODS's synaptic update rule.

## Install

Python 3.10+ and PyTorch are required. NumPy is included to avoid PyTorch's optional NumPy initialization warning and to support future analysis tools.

```bash
py -m pip install -r requirements.txt
```

## Existing single-condition run

The original quick experiment remains available:

```bash
py -m src.train --agent both --episodes 2000 --eval-episodes 100
```

## Multi-condition research run

A quick smoke-scale study:

```bash
py -m src.experiments --seeds 1,2 --episodes 300 --eval-episodes 30 --eval-interval 100 --conditions local_sparse,global_sparse --agents static_fc,gru_fc,metods
```

A broader comparison with five independent training seeds:

```bash
py -m src.experiments --seeds 1,2,3,4,5 --episodes 2000 --eval-episodes 100 --eval-interval 100
```

Choose conditions or agents:

```bash
py -m src.experiments --conditions local_sparse,local_dense --agents static_fc,gru_fc,metods
```

Available conditions:

| Condition | Observation | Reward | Maze | Question |
|---|---|---|---|---|
| `local_sparse` | Local 3x3 | Goal only | 9x9, 100 steps | Reference task |
| `local_dense` | Local 3x3 | Goal + distance progress | 9x9, 100 steps | Does dense feedback reduce MetODS's advantage? |
| `global_sparse` | Full map + agent position | Goal only | 9x9, 100 steps | Does removing spatial partial observability reduce the need for memory? |
| `large_maze_sparse` | Local 3x3 | Goal only | 13x13, 100 steps | Does maze size alone increase the value of accumulated experience? |
| `long_horizon_sparse` | Local 3x3 | Goal only | 9x9, 160 steps | Does a longer episode alone favor within-episode adaptation? |
| `dead_end_memory` | Local 3x3 | Hidden fixed goal; revisit penalty | 9x9, 160 steps | Does persistent memory reduce repeated dead-end exploration? |
| `high_branching_memory` | Local 3x3 | Hidden fixed goal at a dead-end; revisit penalty | 13x13, 240 steps; 8-12 non-goal dead ends | Does persistent memory help track a larger set of explored branches? |

The goal remains hidden in all conditions. Dense reward adds a small shortest-path-distance progress signal; the +10 goal reward remains. Cross-condition cumulative rewards should not be compared directly because reward scales differ.

## Recorded results

The output directory (default `results/condition_study/`) contains:

- `experiment.json`: complete run configuration, hypotheses, device, PyTorch version, seeds, and hyperparameters.
- `runs.csv`: final evaluation result for every condition × agent × training seed, including parameter count and dead-end exploration metrics.
- `summary.csv`: mean and standard deviation across training seeds for each condition and agent.
- `advantages.csv`: MetODS minus each baseline for success/reward, baseline minus MetODS for first-reward steps, baseline minus MetODS for dead-end revisits and repeated branch entries, and MetODS minus baseline for branch coverage. Positive values favor MetODS.
- `learning_curves.csv`: evaluation history throughout training, retaining condition, agent, and seed.
- `evaluation_mazes.csv`: per-evaluation-maze outcomes and exploration metrics, including maze seed, branch coverage, repeated branch entries, initial goal distance, and free-cell count.
- `<condition>/<agent>/seed_<N>/model.pt`: trained model checkpoint.

The evaluation mazes are deterministic and shared across agents within the same condition and seed. Training seeds are independent. Evaluation is deterministic (argmax action selection). The high-branching condition reserves one dead-end endpoint for the hidden goal and generates 8-12 additional dead-end branches. It retains the 14-value local observation.  The dead_end_memory task keeps the goal fixed for the episode, does not relocate the agent after success, and records unique dead ends and revisits. Re-entering an already discovered dead end incurs a penalty. The dead-end metrics are zero for the other conditions.

## How to decide that a condition favors MetODS

Do not judge from one run or from Static FC alone.

1. Compare MetODS against Static FC to measure the total advantage over a memoryless policy.
2. Compare MetODS against GRU-FC to test whether the advantage is specific to dynamic synapses.
3. Check whether the sign of the advantage is consistent across independent training seeds.
4. Inspect standard deviations and learning curves. A higher final mean with unstable runs is weak evidence.
5. Only compare cumulative reward within the same reward condition. Compare success rate and first-reward step across conditions with care.
6. Treat the result as preliminary when only two or three seeds are used. Increase the seed count before making a strong claim.

## Tests

```bash
py -m unittest discover -s tests -v
```

Run the high-branching condition with:

```bash
py -m src.experiments --seeds 1,2,3,4,5,6,7,8,9,10 --episodes 1000 --eval-episodes 50 --eval-interval 100 --conditions high_branching_memory --agents static_fc,gru_fc,metods --output-dir results/high_branching_memory
```

Before the full run, use a smoke test:

```bash
py -m src.experiments --seeds 1 --episodes 2 --eval-episodes 2 --eval-interval 1 --conditions high_branching_memory --agents static_fc,gru_fc,metods --output-dir results/high_branching_memory_smoke
```

See [docs/design.md](docs/design.md) for the detailed experimental rationale and interpretation rules, [docs/experiments/dead_end_memory.md](docs/experiments/dead_end_memory.md) for the first task's results, and [docs/experiments/high_branching_memory.md](docs/experiments/high_branching_memory.md) for the new protocol.

## Reference

Chalvidal, M., Serre, T., and VanRullen, R. (2022). *Meta-Reinforcement Learning with Self-Modifying Networks*. NeurIPS 2022. https://arxiv.org/abs/2202.02363
