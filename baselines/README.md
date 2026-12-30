# Query refinement baselines

For [Figure R5](../results/05_competitors/overall/), run `python -m baselines.overall /tmp/omnitune-r5`. This runs partitioned MCTS and UCB1 on observed domains.

## Earlier grid experiments

Run from the repository root with OmniTune dependencies and local config.py in place. The benchmark loader imports the model configuration, but neither search calls a model. Task IDs come from results/00_benchmarks/tasks.csv.

```python
from baselines.scorer import TaskScorer
from baselines.hill_climbing import hill_trace
from baselines.mcts import trajectory

scorer = TaskScorer("complex_01")
try:
    hill = hill_trace(scorer, seed=42, cap=25)
    tree = trajectory(scorer, seed=42, cap=25)
    print(hill[-1][2], tree[-1]["incumbent_assignment"])
finally:
    scorer.close()
```

Hill climbing proposes one predicate edit per step and restarts after five consecutive misses. Each trace entry contains the proposal, its score, the best assignment, its score, and a restart flag.

MCTS uses UCT to select partitions of the predicate grid and samples without replacement. It requires an infeasible starting query and a budget smaller than the grid size. Each step records the sampled assignment, SQL, reward, and best result so far.

Both budgets exclude the original query. Hill climbing counts repeated proposals against its budget.
