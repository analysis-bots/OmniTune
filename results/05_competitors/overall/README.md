# Overall comparison across 32 queries

[Success rate](success_plot.pdf) · [Optimality](optimality_plot.pdf) · [Means and 95% intervals](summary.csv)

Both PDFs are cropped for LaTeX. Each query has equal weight. The [success](success_queries.csv) and [optimality](optimality_queries.csv) tables contain the values used for each query. Failed searches score zero for optimality.

OmniTune uses Gemini 3 Flash and averages five archived runs per query. Random uses the four historical workload means, each covering eight queries. No per-query Random observations were available, so its interval fields are blank.

MCTS and UCB1 each used one run of 25 proposals per query (seed 20261001), including repeated draws. Neither partitions the domain. UCB1 selects a predicate to resample from the original query. MCTS progressively expands predicate assignments from the original query using UCT. For Range, both search methods require at least one shared result row. The archived methods retain their original evaluation rules and budgets. The comparison is descriptive.

Intervals are the 2.5th and 97.5th percentiles of 50,000 bootstrap means over 32 queries, sampled with replacement using NumPy default_rng(42). They reflect variation across queries, not across search seeds.
