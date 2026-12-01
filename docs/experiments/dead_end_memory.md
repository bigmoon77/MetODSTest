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

## Initial result: 5 seeds, 1000 training episodes

The first full run used training seeds 1–5, 50 deterministic evaluation episodes at each checkpoint, and checkpoints every 100 training episodes. The run completed all 15 policy/seed combinations. The committed raw data is in `results/dead_end_memory/`.

### Final checkpoint summary

Values below are means across the five training seeds. Rates and counts are averaged over the 50 evaluation episodes per seed.

| Metric | Static FC | GRU-FC | MetODS |
|---|---:|---:|---:|
| Success rate | 10.4% | 10.4% | 10.0% |
| Success rate std across seeds | 2.19% | 2.97% | 4.00% |
| First reward step | 143.780 | 143.740 | 144.524 |
| Cumulative reward | 1.040 | 1.040 | 0.892 |
| Dead-end visits | 0.168 | 0.268 | 0.364 |
| Dead-end revisits | 0.000 | 0.000 | 0.216 |
| Unique dead ends entered | 0.168 | 0.268 | 0.148 |
| Total dead ends in maze | 2.848 | 2.848 | 2.848 |
| Visited-cell ratio | 13.68% | 14.20% | 13.17% |

The standard deviations for the remaining metrics are available in `summary.csv`. The paired differences in `advantages.csv` are calculated per training seed before aggregation.

### Paired comparison against MetODS

| Difference (MetODS minus baseline, except revisit delta) | vs Static FC | vs GRU-FC |
|---|---:|---:|
| Success rate | -0.4 percentage points | -0.4 percentage points |
| First reward step (baseline minus MetODS) | -0.744 | -0.784 |
| Cumulative reward | -0.148 | -0.148 |
| Revisit delta (baseline minus MetODS) | -0.216 | -0.216 |

Positive revisit delta would favor MetODS. The negative values mean MetODS had more dead-end revisits on average. The revisit events were concentrated in training seed 2: MetODS recorded 1.08 revisits per evaluation episode for that seed and zero for each of the other four seeds. Static FC and GRU-FC recorded zero revisits in every seed.

### Interpretation

- H1 is not supported by this run: neither recurrent model showed fewer dead-end revisits than Static FC. All five Static FC and GRU-FC seed-level evaluations had zero revisits.
- H2 is not supported: MetODS did not outperform GRU-FC on success rate, cumulative reward, unique dead ends, or revisits.
- H3 is not supported either: MetODS did not show a reliable advantage over Static FC.
- The mean maze contained about 2.85 dead ends, while each policy entered only a small fraction of them on average. The task therefore elicited very little dead-end exploration.
- MetODS' revisit mean is driven by one seed, and its across-seed variability is high. This is not evidence of a stable architecture-level effect.
- The final success rates are close and the sample is only five training seeds. Treat these as preliminary descriptive results, not a statistical demonstration that the architectures are equivalent.

The key limitation is task sensitivity. In this maze distribution, policies rarely reached dead ends, so the revisit metric had almost no opportunity to distinguish memory strategies for Static FC and GRU-FC. Low revisit counts here mostly indicate that revisiting was not observed; they do not establish that an agent remembered and avoided previously explored branches. MetODS' higher count in one seed is also insufficient to infer a general failure mode.

The current revisit metric only counts re-entry into a dead-end cell. It does not measure revisiting ordinary corridor cells, remembering which branches have been fully searched, or selecting a new branch after discovering that another branch was unproductive.

## Follow-up experiment: controlled high-branching exploration (implemented)

The next experiment should increase the amount of exploration history that can be useful, while preserving partial observability and keeping the three policy inputs identical.

Proposed design changes:

1. Generate mazes with a controlled target number of non-goal dead ends (initial target: 8–12), rather than relying on the current generator's low and variable dead-end count.
2. Keep the goal fixed and hidden for the entire episode. Place it so that reaching it usually requires investigating multiple branches, while avoiding a deterministic route that can be memorized from the start.
3. Increase the maze area and episode horizon together (for example, 13x13 and 240 actions) so the task provides enough time to explore several branches.
4. Keep the same local observation format and hide coordinates, visited-cell maps, dead-end markers, and branch-completion labels from the policy.
5. Use matched evaluation mazes across all three agents. Record maze-level dead-end count and difficulty so differences in task samples cannot explain policy differences.
6. Retain success, first reward step, cumulative reward, unique dead ends, dead-end revisits, and visited-cell ratio. Add branch coverage (distinct dead-end branches entered divided by available dead-end branches) and repeated branch-entry count, if branch identity can be defined unambiguously by the environment.
7. Inspect per-seed and per-maze distributions, not only means. Increase to at least 10 training seeds if the revised task produces enough exploration events to make the memory metrics informative.

This follow-up is now implemented as the `high_branching_memory` condition in `src/experiments.py`, using `src/high_branching_maze.py`. Tests in `tests/test_high_branching_maze.py` cover the requested branch count, connectivity, hidden goal placement, local observation shape, deterministic matched generation, and branch metrics. The experiment writes per-maze evaluation records to `evaluation_mazes.csv` so branch coverage and maze difficulty can be inspected individually. Run the smoke test and inspect actual exploration coverage before starting the 10-seed study.

See [high_branching_memory.md](high_branching_memory.md) for the run protocol and interpretation rules.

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
