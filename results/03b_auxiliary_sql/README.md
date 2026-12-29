# Auxiliary SQL for derived attributes

[All experiment results](../README.md) · [CSV index](../index.csv)

This experiment evaluates a reconstruction of the SQL generator. Four TPC-H tasks each have two aggregate targets and three generations, giving 24 generated statements per prompt. The `sql` prompt is the initial version. The `sql_explicit` follow-up explicitly handles the grouping and HAVING clause.

Join on `prompt_version`, `task`, `target` and `rep`. Each query has one full-data check and one fixture check. `correct_on_both` requires correct bounds on both. The original prompt passed 7/24 and the revised prompt passed 24/24 on the same cases. Additional reference bounds across legal WHERE settings are separate from the two evaluation inputs.

## Reproduce the comparison

The [generator](../../experiments/revision_wizard/generate_sql.py) defaults to `AUXILIARY_SQL_TEMPLATE` from the [prompt library](../../opro/opro_prompt_templates.py). It removes all `HAVING` predicates, keeps `FROM`, joins, `WHERE` and every grouping key, and computes the target aggregate once per group. An outer query takes the minimum and maximum across those groups. Changing the row filters can change these bounds. The benchmark's fixed predicate domains remain unchanged.

From the repository root, preview the eight prompts and replay the saved responses without an API key.

```sh
python -m experiments.revision_wizard.generate_sql --preview
python -m experiments.revision_wizard.score_sql --archived
python -m experiments.revision_wizard.score_sql --archived --baseline
```

The [scorer](../../experiments/revision_wizard/score_sql.py) extracts a single fenced SQL block when present and compares both bounds with independently grouped TPC-H data and a diagnostic fixture. The archived runs used GPT-4o-mini with three generations per target.

For fresh generations with the original model settings, configure `OPENAI_API_KEY` and run the generator without `--preview`. This can make up to 24 billed calls. Run the scorer without `--archived` to evaluate the saved outputs. Both commands accept `--baseline` for the original control and retain `--explicit` as an alias for the default. Each version has its own cache in `output/revision_wizard/`. Supply the same new `--output-dir` to both commands for an independent run.

## Files

| File | Rows | Level | Contents |
|---|---:|---|---|
| [bounds_checks.csv](bounds_checks.csv) | 96 | raw | Expected and observed bounds on one data source per generated SQL statement |
| [generations.csv](generations.csv) | 48 | raw | Generated SQL and joint correctness on the full data and fixture |
| [reference_bounds.csv](reference_bounds.csv) | 20 | reference | Independent bounds for source, diagnostic fixture and available predicate sweeps |
