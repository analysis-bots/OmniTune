# Model size and Top-k

[All experiment results](../README.md) · [CSV index](../index.csv)

Ministral 3 Instruct used local Q4_K_M checkpoints for 3B, 8B and 14B. Both stages used the same size. The model selected regions and predicate values under a constrained JSON schema. The SQL builder rendered the queries. Each size used eight Top-k tasks, three seeds, two regions and three assignments per region. Join on `size`, `task` and `seed`, adding region and assignment for proposals.

| Size | Feasible SQL proposals | Feasible final returns |
|---|---:|---:|
| 3B | 63/144 | 22/24 |
| 8B | 50/144 | 21/24 |
| 14B | 71/144 | 21/24 |

The [8B and 14B comparison](comparison_8b_14b.csv) is a selected view of the same experiment. Use rows with `task=All` for the two bars per size. The higher share of feasible proposals at 14B did not increase final success. A run's proposals are dependent. The three-size data show no consistent increase in final success.

Final feasibility requires a nonempty result and mean Top-10 violation at most 0.40. The stricter check also requires the returned SQL to have been proposed within a valid region. In the paired table, 1 means a larger-model win, −1 a smaller-model win and 0 a tie. Filter to both models feasible for edit-distance comparisons. The earlier folder holds the cross-family, Gemini and Gemma analyses.

## Files

| File | Rows | Level | Contents |
|---|---:|---|---|
| [by_task.csv](by_task.csv) | 8 | summary | Feasible final returns out of three seeds at each size |
| [candidates.csv](candidates.csv) | 432 | raw | One of six proposed SQL statements in a run, including feasibility and region membership |
| [comparison_8b_14b.csv](comparison_8b_14b.csv) | 18 | summary | Two-model figure values overall and per task, selected from the full grid |
| [model_calls.csv](model_calls.csv) | 576 | raw | Constrained JSON output and token use for a single region or assignment call |
| [pairs.csv](pairs.csv) | 72 | paired | Matched task and seed pair with the larger model win indicator |
| [settings.csv](settings.csv) | 1 | settings | Shared budget, decoding settings, seeds and task identifiers |
| [summary.csv](summary.csv) | 3 | summary | Full results for all three checkpoint sizes |
| [trend.csv](trend.csv) | 1 | summary | Three-size exact task-blocked trend test and task pattern counts |
| [trials.csv](trials.csv) | 72 | raw | Ministral 3 run with returned SQL, feasibility, distance and stage counts |

## Earlier

| File | Rows | Level | Contents |
|---|---:|---|---|
| [earlier/gemini3_final_returns.csv](earlier/gemini3_final_returns.csv) | 40 | raw | Gemini 3 Flash Top-k final outcome |
| [earlier/gemini_group_counts.csv](earlier/gemini_group_counts.csv) | 58 | raw | Group counts in the diagnostic tasks |
| [earlier/gemma_replay.csv](earlier/gemma_replay.csv) | 16 | raw | Gemma response by checkpoint, task and stage |
| [earlier/gemma_replay_scores.csv](earlier/gemma_replay_scores.csv) | 16 | raw | Gemma first-turn stage validity |
| [earlier/historical_matched_prefix.csv](earlier/historical_matched_prefix.csv) | 24 | raw | Cross-family run after SQL budget matching |
| [earlier/meps_subspaces.csv](earlier/meps_subspaces.csv) | 58 | raw | MEPS region with feasibility and optimum checks |
| [earlier/topk_prefix.csv](earlier/topk_prefix.csv) | 64 | raw | Top-k archived search trajectory before budget matching |
| [earlier/topk_proposals.csv](earlier/topk_proposals.csv) | 1,194 | raw | Logged SQL in the first Top-k and matched historical trajectories |
