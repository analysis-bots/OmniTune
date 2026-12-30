# Overall comparison across 32 queries

[Success rate](success_plot.pdf) · [Optimality](optimality_plot.pdf) · [Means and 95% intervals](summary.csv)

Both PDFs are cropped for LaTeX. Each query has equal weight. The [success](success_queries.csv) and [optimality](optimality_queries.csv) tables contain the values used for each query. Failed searches score zero for optimality.

OmniTune uses Gemini 3 Flash and averages five archived runs per query. Random uses the four historical workload means, each covering eight queries. No per-query Random observations were available, so its interval fields are blank.

## Figure R5 — partitioned search

MCTS solved 18 of 32 queries (56.25%) and UCB1 solved 22 (68.75%). Their mean optimality scores were 33.19% and 39.06%, respectively. Each method used one run of 25 proposals per query with seed 20261001. For Range, a successful proposal must share at least one row with the original result. Historical Gemini and Random results retain their original protocols.

Both methods sample full assignments using observed numeric bounds and nonempty category subsets. MCTS uses the UCT node and reward from baselines/mcts.py, recursively splitting the largest coordinate range. Its search reward uses constraint feasibility, with Range overlap applied when reporting results. UCB1 splits the first eligible numeric coordinate into four fixed arms, samples other coordinates independently, and receives a binary success reward including Range overlap. The original query is the distance reference.

Run the [Figure R5 driver](../../../baselines/overall.py) from the configured repository root with Matplotlib and the benchmark dependencies installed.

```sh
python -m baselines.overall /tmp/omnitune-r5
```

The driver generates queries.csv with all 1,600 proposals, the two per-query tables, summary.csv and both PDFs. It reuses the archived Gemini columns and Random means. The standalone trajectory function in baselines/mcts.py uses the older manifest grid for a separate experiment.

Intervals are the 2.5th and 97.5th percentiles of 50,000 bootstrap means over 32 queries, sampled with replacement using NumPy default_rng(42). They reflect variation across queries, not across search seeds.
