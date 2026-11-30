# MetODS Maze Experiment

A small research sandbox for comparing a static fully connected policy with a MetODS-style self-modifying policy on partially observable maze navigation.

## Status

Initial implementation is being established. The experiment is inspired by Chalvidal et al., *Meta-Reinforcement Learning with Self-Modifying Networks* (NeurIPS 2022). It is an educational reproduction, not an exact reproduction of the paper's benchmark.

## Planned experiment

- Generate randomized, connected mazes.
- Give the agent only a local 3x3 wall observation.
- Keep the goal location hidden; reward is the only goal signal.
- Compare a static FC policy against a policy with recurrent MetODS-style dynamic synapses.
- Train meta-parameters across maze episodes and evaluate on held-out maze seeds.
- Report first-reward steps, success rate, cumulative reward, and learning curves.

## Requirements

Python 3.10+ and PyTorch. Install with:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python -m src.train --episodes 2000 --eval-episodes 100
```

See [design.md](docs/design.md) for the experimental design and current limitations.

## Reference

Chalvidal, M., Serre, T., and VanRullen, R. (2022). *Meta-Reinforcement Learning with Self-Modifying Networks*. NeurIPS 2022. https://arxiv.org/abs/2202.02363
