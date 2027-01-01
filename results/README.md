# OmniTune experiment results

The [current baseline values](00_benchmarks/figure_values/current_baselines.csv) cover four workloads, three models and three methods. Each of the 72 entries summarizes eight queries. Its sample SD measures variation across queries.

The original Mistral OmniTune evaluation has **30/32 successes (93.75%, rounded to 93.8%)**. Top-k, Range and Complex each have 8/8. Diversity has **6/8 (75%)**. ACSIncome1 and COMPAS1 failed. Each query contributes one archived return. Mean optimality is 77.24% for Range, 72.52% for Diversity and 81.65% overall. No repeat-level SD or best-of-five estimate is available for Mistral.

The recovered paper exports are historical evidence. The later Diversity export combines seven October 13 new-prompt results with an October 14 Students1 rerun under a revised constraint. Its 8/8 and 95.27% optimality belong to that separate selection. The recovered Range export uses a different normalization. Neither replaces the original observations.

[Original counts](06_baseline_sd/mistral_original.csv) · [Query records](06_baseline_sd/observations.csv) · [Historical exports](00_benchmarks/mistral_paper_recovered/)



Start with the trial files below. Each experiment folder also lists its detailed records, earlier versions and summaries. The [CSV index](index.csv) gives the path, unit of observation, row count, column count and SHA-256 checksum for every data file.

| Experiment | Start here | What one row represents |
|---|---|---|
| [00 · Original benchmarks and exact evaluation](00_benchmarks/) | [GPT-5.6 Luna](00_benchmarks/gpt56_luna/trials.csv) · [GPT-6 Luna](00_benchmarks/gpt6_luna_omnitune/trials.csv) · [Gemini 3 Flash](00_benchmarks/gemini3_flash/trials.csv) · [Exact panel](00_benchmarks/exact_panel/trials.csv) | One returned query or recorded failure. The exact panel rescores a subset. |
| [01 · Reasoning and ablations](01_reasoning/) | [60 trials](01_reasoning/trials.csv) · [Engine returns](01_reasoning/engine_returns.csv) | One effort, configuration, task and seed. There are 40 fresh runs and 20 earlier controls. |
| [02 · Hill climbing](02_hill_climbing/) | [480 matched trials](02_hill_climbing/matched_trials.csv) · [1,440 budget comparisons](02_hill_climbing/matched_prefixes.csv) | One OmniTune run paired with hill climbing at the same SQL evaluation budget. |
| [03a · Wizard Python](03a_wizard/) | [500 execution checks](03a_wizard/luna_decisions.csv) · [20 programs and verdicts](03a_wizard/luna_programs.csv) · [Earlier experiments](03a_wizard/earlier/) | One program on one test input, or one program for the judge verdicts. All four requests are included. |
| [03b · Auxiliary SQL](03b_auxiliary_sql/) | [48 generated queries](03b_auxiliary_sql/generations.csv) · [96 bounds checks](03b_auxiliary_sql/bounds_checks.csv) | One generated query, or one execution on the source data or diagnostic fixture. |
| [04 · Model size and Top-k](04_model_size/) | [72 runs](04_model_size/trials.csv) · [432 SQL candidates](04_model_size/candidates.csv) · [8B and 14B figure data](04_model_size/comparison_8b_14b.csv) | One model, task and seed, or one of six proposals in a run. The raw files retain all three sizes. |
| [05 · Competitor comparisons](05_competitors/) | [Li skylines](05_competitors/li/trials_grid_ps.csv) · [Shetiya ranges](05_competitors/shetiya/trials.csv) · [MCTS at 100](05_competitors/mcts/mcts_trials.csv) · [Mistral](05_competitors/mcts/mistral_task_pairs.csv) | Skyline sets, SQL intervals, or heuristic search trajectories. See the study notes for repeat counts. |
| [06 · Baseline plots with SD](06_baseline_sd/) | [Query variation](06_baseline_sd/by_query/) · [Repeat variation](06_baseline_sd/by_repeat/) · [Search](06_baseline_sd/search/) · [Competitors](06_baseline_sd/competitors/) · [Bar statistics](06_baseline_sd/bar_statistics.csv) | Each bar shows a mean with sample SD where estimable. The study guide explains the sampling units. |

## How to use these files

- The [32 task specifications](00_benchmarks/tasks.csv) give SQL, allowed predicate domains, constraints and feasibility thresholds. The [input manifest](00_benchmarks/datasets.csv) lists the data files and their hashes.
- Read as UTF-8 CSV with a CSV parser. SQL and Python fields can span lines. Array and object fields may contain JSON. Blank fields usually mean unavailable or inapplicable. Keep explicit failures in the relevant denominator.
- Counts overlap. A trial can appear as a return, a set of proposals, a rescored observation and a row in a summary. The file index identifies each table's purpose. Do not pool these rows as independent trials.
- The earlier exports retain their original metric names and scoring conventions. A source path identifies the original run log or export. Raw provider payloads, environment files and private machine paths are omitted. Generated code is recorded as text for inspection.
- On GitHub, use **Download raw file** for the full CSV if the preview is truncated. For a local copy, run the following in a terminal.

```sh
git clone --filter=blob:none --sparse https://github.com/analysis-bots/OmniTune.git
cd OmniTune
git sparse-checkout set results
```
