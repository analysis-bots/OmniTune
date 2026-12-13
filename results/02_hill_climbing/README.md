# Budget-matched hill climbing

[All experiment results](../README.md) · [CSV index](../index.csv)

Three backends each contribute 32 tasks and five repeats. Join the paired tables on `model`, `task` and `run`. Each hill trace is keyed by `task`, `seed` and `step`. The same trace is reused for matching seeds. Stop at the pair's `evaluations` count to reproduce the primary comparison.

The `omni_` fields refer to the returned SQL. The `omni_best_` fields describe the best result found along the way. The `hill25_` columns use a fixed 25-step budget. Positive comparison flags favor OmniTune, negative values favor hill climbing and zero means a tie. Logged step scores can have lower precision than the rescored return.

## Files

| File | Rows | Level | Contents |
|---|---:|---|---|
| [hill_steps.csv](hill_steps.csv) | 8,000 | raw | Hill-climbing step for a task and seed, shared by matching runs |
| [matched_prefixes.csv](matched_prefixes.csv) | 1,440 | raw | Paired results at caps of 5, 10 and 25 evaluations |
| [matched_trials.csv](matched_trials.csv) | 480 | raw | OmniTune and hill climbing at the same evaluation budget, including both returned SQL queries |
| [omnitune_steps.csv](omnitune_steps.csv) | 6,428 | raw | OmniTune proposal and logged scores for a matched model, task and run |
| [summary.csv](summary.csv) | 15 | summary | Paired comparison by backend and task family |
