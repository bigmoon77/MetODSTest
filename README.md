# MetODS Maze Experiment

A small research sandbox for comparing a static fully connected policy with a MetODS-style self-modifying policy on partially observable maze navigation.

## Experiment

- Generate a fresh connected 9x9 maze for every episode.
- Expose only the agent's local 3x3 wall view, previous action, and previous reward.
- Keep the goal hidden; reaching it yields +10 and relocates the agent to a random free cell.
- Compare a memoryless FC policy with a policy whose synaptic matrix changes recursively during an episode.
- Train the policies with episodic policy gradients and evaluate on independent maze seeds.

The MetODS update follows the recursive read/write structure from Chalvidal et al. (NeurIPS 2022). This is a small educational implementation, not an exact reproduction of the paper's maze benchmark.

## Setup

Python 3.10+ and PyTorch are required.

```bash
python -m pip install -r requirements.txt
```

## Run the experiment

Train both agents:

```bash
python -m src.train --agent both --episodes 2000 --eval-episodes 100
```

Choose one agent, recursion depth, neuron count, or device:

```bash
python -m src.train --agent metods --recursion-depth 2 --neurons 32 --device auto
```

Use `--device cpu` to force CPU execution or `--device cuda` to require CUDA.

Training progress is printed to the console. The `results/` directory receives one evaluation CSV and one PyTorch checkpoint per agent.

## Tests

```bash
python -m unittest discover -s tests -v
```

See [docs/design.md](docs/design.md) for task details, metrics, interpretation, and follow-up experiments.

## Reference

Chalvidal, M., Serre, T., and VanRullen, R. (2022). *Meta-Reinforcement Learning with Self-Modifying Networks*. NeurIPS 2022. https://arxiv.org/abs/2202.02363
