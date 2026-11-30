# Dead-End Memory Experiment

## Research question

Does within-episode memory help an agent remember which dead-end branches it has already explored, avoid revisiting them, and find a hidden goal more efficiently?

## Environment

- Maze size: 9x9.
- Episode horizon: 160 actions.
- Maze: randomized connected maze from the existing maze generator, including its small number of extra passages.
- Observation: unchanged local 3x3 wall patch, previous action one-hot, and previous reward. The goal and dead-end identities are hidden.
- Goal: one fixed hidden free cell for the entire episode.
- Start: selected from non-goal junction/corridor cells with degree at least two when possible.
- Success: entering the goal gives +10 and terminates the episode. The agent is not relocated.
- Dead end: a non-goal free cell with exactly one traversable neighbor.
- First dead-end entry: no additional reward.
- Re-entry into an already discovered dead end: -0.5 penalty.
- Blocked movement: the agent remains in place.

The agent receives no explicit visited-cell map, coordinate, dead-end marker, or dead-end count. The policy must infer useful exploration history from its observation sequence and internal state.

## Compared policies

- Static FC: no persistent hidden state.
- GRU-FC: recurrent hidden state.
- MetODS: dynamically updated synaptic state.

All models receive the same 14-element observation. The condition changes the task structure, not the input representation.

## Metrics

Record:
- Success rate.
- First reward step (steps to the hidden goal; horizon if unsuccessful).
- Cumulative reward.
- dead_end_visits: total entries into non-goal dead-end cells.
- dead_end_revisits: entries into dead-end cells already visited earlier in the same episode.
- unique_dead_ends: distinct dead-end cells entered.
- total_dead_ends: number of non-goal dead-end cells in the generated maze.
- visited_cell_ratio: visited free cells divided by all free cells.

A lower revisit count is favorable only when success and exploration coverage remain comparable. A policy that never explores may have few revisits but also fail to find the goal.

## Hypotheses

- H1: GRU-FC and MetODS will revisit fewer dead ends than Static FC because both can preserve information across steps.
- H2: MetODS may outperform GRU-FC if dynamic synaptic updates are particularly effective at storing and using multiple branch outcomes.
- H3: If MetODS only beats Static FC, but not GRU-FC, the result supports a general memory benefit rather than a MetODS-specific advantage.

## Run command

Use a separate output directory so existing results remain unchanged:

    py -m src.experiments --seeds 1,2,3,4,5 --episodes 1000 --eval-episodes 50 --eval-interval 100 --conditions dead_end_memory --agents static_fc,gru_fc,metods --output-dir results/dead_end_memory

Initial smoke test:

    py -m src.experiments --seeds 1 --episodes 2 --eval-episodes 2 --eval-interval 1 --conditions dead_end_memory --agents static_fc,gru_fc,metods --output-dir results/dead_end_memory_smoke

## Interpretation cautions

- Use the same training seeds and evaluation maze seeds for all three policies.
- Five training seeds are preliminary; increase to at least 10 when the initial run is promising.
- Success rates may remain low in randomly generated mazes with a finite horizon.
- Dead-end revisits depend on how much of the maze the agent explores. Interpret them with success, first reward step, unique dead ends, and visited-cell ratio.
- This task tests within-episode exploration memory. It does not establish that the model can build a general-purpose spatial map.
- Compare cumulative reward within this condition, not directly with dense-reward conditions.
