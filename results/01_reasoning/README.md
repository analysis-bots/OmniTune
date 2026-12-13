# Reasoning and ablations

[All experiment results](../README.md) · [CSV index](../index.csv)

Gemini 3 Flash ran on Healthcare2 and LawStudents1 with full OmniTune and four ablations. Both fresh settings used two seeds, up to five regions and five assignments per region, with an 8,192-token response cap. Join the files on `reasoning`, `variant`, task ID and `seed`. In the engine table the task ID is `task_id` and the task name is `task`.

- `high` and `minimal_current` are the 20 fresh runs per setting. The 20 `minimal` records are earlier controls.
- `feasible` and `exact` in [trials.csv](trials.csv) use the independent scorer. The engine status is preserved separately. Usage rows count model calls. A random assignment can generate SQL without a model call.

## Files

| File | Rows | Level | Contents |
|---|---:|---|---|
| [engine_returns.csv](engine_returns.csv) | 60 | raw | Raw engine return and token, timing and outcome fields for each trial |
| [proposals.csv](proposals.csv) | 821 | raw | SQL proposal in the reasoning and ablation logs |
| [trials.csv](trials.csv) | 60 | raw | Independently rescored return for each effort, task, variant and seed |
| [usage.csv](usage.csv) | 728 | raw | Recorded model API event linked to its trial |
