# Auxiliary SQL for derived attributes

[All experiment results](../README.md) · [CSV index](../index.csv)

This experiment evaluates a reconstruction of the SQL generator. Four TPC-H tasks each have two aggregate targets and three generations, giving 24 generated statements per prompt. The `sql` prompt is the initial version. The `sql_explicit` follow-up explicitly handles the grouping and HAVING clause.

Join on `prompt_version`, `task`, `target` and `rep`. Each query has one full-data check and one fixture check. `correct_on_both` requires correct bounds on both. The original prompt passed 7/24 and the revised prompt passed 24/24 on the same cases. Additional reference bounds across legal WHERE settings are separate from the two evaluation inputs.

## Files

| File | Rows | Level | Contents |
|---|---:|---|---|
| [bounds_checks.csv](bounds_checks.csv) | 96 | raw | Expected and observed bounds on one data source per generated SQL statement |
| [generations.csv](generations.csv) | 48 | raw | Generated SQL and joint correctness on the full data and fixture |
| [reference_bounds.csv](reference_bounds.csv) | 20 | reference | Independent bounds for source, diagnostic fixture and available predicate sweeps |
