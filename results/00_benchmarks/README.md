# Original benchmarks and exact evaluation

[All experiment results](../README.md) · [CSV index](../index.csv)

The [task manifest](tasks.csv) defines the four benchmark families. The original archives include full runs, partial campaigns, reruns and separate scoring analyses. Use the trial tables for run-level results. A line in a proposals file represents one logged SQL evaluation, with scores at the precision printed by the engine.

| Campaign | Trial data | Coverage |
|---|---|---|
| GPT-5.6 Luna | [Trials](gpt56_luna/trials.csv) | Seven arms, 32 tasks and five repeats per arm. |
| GPT-6 Luna | [OmniTune](gpt6_luna_omnitune/trials.csv) · [Direct](gpt6_luna_direct/trials.csv) | 160 runs per method. The OmniTune file records engine and local scores separately. |
| Gemini 3 Flash | [Trials](gemini3_flash/trials.csv) | Filter on `in_primary_comparison=True` for the 480 primary records. Also includes the superseded Range runs, ablations, partial runs and the high-effort pilot. |
| Gemini 2.5 Flash-Lite | [Trials](gemini25/trials.csv) | 907 recorded runs. Some arms are partial. Retain finalized output failures. |
| Gemini 3.1 Flash-Lite | [Trials](gemini31_lite/trials.csv) | 229 additional ablation runs. The combined ablation selection reuses observations. |
| Earlier models | [Refinement records](historical/refinement_runs.csv) · [Five-run exports](historical/five_run_exports/refinement_runs.csv) | Historical log extractions. Some older records have no model or repeat label. |
| Exact evaluation | [Eight tasks](exact_panel/trials.csv) · [GPT-6 Luna](exact_panel/gpt6_luna_trials.csv) · [TPC-H3](exact_panel/tpch3_trials.csv) | SQL returns rescored against the [enumerated optima](exact_panel/optima.csv). |

In the campaign archives, use the source file, arm, task ID and run to distinguish repeated attempts. A missing proposal means no corresponding evaluation was logged. Direct baselines use the logged iteration as the step. A model call can fail before producing a candidate. Cost and time fields are per run unless a table aggregates them.

The historical `derived_alignment` folder contains legacy post-processing with rescaling to paper values. These tables are for audit only. Use the original run tables for measured results. Budget analyses, comparisons and plot values reuse earlier observations.

## Mistral evaluation

The original Mistral OmniTune evaluation has **30/32 successes (93.75%, rounded to 93.8%)**. Top-k, Range and Complex each have 8/8. Diversity has **6/8 (75%)**. ACSIncome1 and COMPAS1 failed. Each query contributes one archived return. Mean optimality is 77.24% for Range, 72.52% for Diversity and 81.65% overall. No repeat-level SD or best-of-five estimate is available for Mistral.

The recovered paper exports are historical evidence. The later Diversity export combines seven October 13 new-prompt results with an October 14 Students1 rerun under a revised constraint. Its 8/8 and 95.27% optimality belong to that separate selection. The recovered Range export uses a different normalization. Neither replaces the original observations.

[Original counts](../06_baseline_sd/mistral_original.csv) · [Historical exports](mistral_paper_recovered/)

## Files

| File | Rows | Level | Contents |
|---|---:|---|---|
| [datasets.csv](datasets.csv) | 17 | settings | Input file dimensions and SHA-256 digest |
| [tasks.csv](tasks.csv) | 32 | settings | Benchmark task, SQL, domains, constraints and success threshold |

## Ablation selection

| File | Rows | Level | Contents |
|---|---:|---|---|
| [ablation_selection/gemini31_flash_lite.csv](ablation_selection/gemini31_flash_lite.csv) | 229 | subset | Gemini 3.1 Flash-Lite trial in the combined ablation analysis |
| [ablation_selection/gemini3_flash.csv](ablation_selection/gemini3_flash.csv) | 411 | subset | Gemini 3 Flash trial in the combined ablation analysis |

## Exact panel

| File | Rows | Level | Contents |
|---|---:|---|---|
| [exact_panel/gpt6_luna_trials.csv](exact_panel/gpt6_luna_trials.csv) | 80 | raw | GPT-6 Luna direct and OmniTune exact panel |
| [exact_panel/optima.csv](exact_panel/optima.csv) | 9 | reference | Enumerated optima for the eight-query panel and TPC-H3 |
| [exact_panel/paired_tests.csv](exact_panel/paired_tests.csv) | 30 | summary | Task-level paired tests for the exact panel |
| [exact_panel/per_task.csv](exact_panel/per_task.csv) | 114 | summary | Exact-panel outcomes by model, arm and task |
| [exact_panel/totals.csv](exact_panel/totals.csv) | 15 | summary | Feasibility and exact-hit totals by model and arm |
| [exact_panel/tpch3_trials.csv](exact_panel/tpch3_trials.csv) | 58 | raw | TPC-H3 supplemental query |
| [exact_panel/trials.csv](exact_panel/trials.csv) | 474 | raw | Rescored SQL for the eight-task exact panel |

## Current baseline figures

The [current baseline table](figure_values/current_baselines.csv) reports 72 means and sample SDs across eight queries. Figure paths identify the corresponding archived plots. The Mistral OmniTune Range and Diversity entries use the recovered exports described above. See the [differences from the archived PDFs](../06_baseline_sd/README.md).

## Gemini 2.5 Flash-Lite

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gemini25/ablation_table4.csv](gemini25/ablation_table4.csv) | 12 | summary | Archived gemini25 ablation table4 |
| [gemini25/primary_comparison.csv](gemini25/primary_comparison.csv) | 5 | summary | Archived gemini25 primary comparison |
| [gemini25/proposals/complex.csv](gemini25/proposals/complex.csv) | 4,877 | raw | Logged SQL evaluation in gemini25 on complex with original engine scores |
| [gemini25/proposals/diversity.csv](gemini25/proposals/diversity.csv) | 5,262 | raw | Logged SQL evaluation in gemini25 on diversity with original engine scores |
| [gemini25/proposals/range.csv](gemini25/proposals/range.csv) | 3,985 | raw | Logged SQL evaluation in gemini25 on range with original engine scores |
| [gemini25/proposals/top_k.csv](gemini25/proposals/top_k.csv) | 4,140 | raw | Logged SQL evaluation in gemini25 on top_k with original engine scores |
| [gemini25/summary.csv](gemini25/summary.csv) | 35 | summary | Archived gemini25 summary |
| [gemini25/trials.csv](gemini25/trials.csv) | 907 | raw | Original gemini25 run including failures and returned SQL |

## Gemini 2.5 budget

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gemini25_budget/exact_baseline_candidate_scores.csv](gemini25_budget/exact_baseline_candidate_scores.csv) | 500 | raw | gemini25 exact baseline candidate scores |
| [gemini25_budget/five_call_baseline_summary.csv](gemini25_budget/five_call_baseline_summary.csv) | 20 | summary | gemini25 five call baseline summary |
| [gemini25_budget/five_call_baseline_trials.csv](gemini25_budget/five_call_baseline_trials.csv) | 640 | raw | gemini25 five call baseline trials |
| [gemini25_budget/five_direct_vs_full_omnitune.csv](gemini25_budget/five_direct_vs_full_omnitune.csv) | 15 | summary | gemini25 five direct vs full omnitune |
| [gemini25_budget/omnitune_failure_audit_candidate_scores.csv](gemini25_budget/omnitune_failure_audit_candidate_scores.csv) | 162 | raw | gemini25 omnitune failure audit candidate scores |
| [gemini25_budget/omnitune_failure_audit_summary.csv](gemini25_budget/omnitune_failure_audit_summary.csv) | 16 | summary | gemini25 omnitune failure audit summary |
| [gemini25_budget/omnitune_failure_audit_trials.csv](gemini25_budget/omnitune_failure_audit_trials.csv) | 80 | raw | gemini25 omnitune failure audit trials |

## Gemini 3.1 Flash-Lite

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gemini31_lite/gemini31_flash_lite_ablation_summary.csv](gemini31_lite/gemini31_flash_lite_ablation_summary.csv) | 7 | summary | Archived gemini31_lite gemini31 flash lite ablation summary |
| [gemini31_lite/gemini3_flash_ablation_summary.csv](gemini31_lite/gemini3_flash_ablation_summary.csv) | 16 | summary | Archived gemini31_lite gemini3 flash ablation summary |
| [gemini31_lite/proposals/complex.csv](gemini31_lite/proposals/complex.csv) | 1,040 | raw | Logged SQL evaluation in gemini31_lite on complex with original engine scores |
| [gemini31_lite/proposals/diversity.csv](gemini31_lite/proposals/diversity.csv) | 1,010 | raw | Logged SQL evaluation in gemini31_lite on diversity with original engine scores |
| [gemini31_lite/proposals/range.csv](gemini31_lite/proposals/range.csv) | 785 | raw | Logged SQL evaluation in gemini31_lite on range with original engine scores |
| [gemini31_lite/proposals/top_k.csv](gemini31_lite/proposals/top_k.csv) | 1,080 | raw | Logged SQL evaluation in gemini31_lite on top_k with original engine scores |
| [gemini31_lite/summary.csv](gemini31_lite/summary.csv) | 23 | summary | Archived gemini31_lite summary |
| [gemini31_lite/trials.csv](gemini31_lite/trials.csv) | 229 | raw | Original gemini31_lite run including failures and returned SQL |

## Gemini 3 Flash

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gemini3_flash/initial_summary.csv](gemini3_flash/initial_summary.csv) | 15 | summary | Gemini 3 Flash initial summary |
| [gemini3_flash/primary_summary.csv](gemini3_flash/primary_summary.csv) | 15 | summary | Gemini 3 Flash primary summary |
| [gemini3_flash/proposals/complex.csv](gemini3_flash/proposals/complex.csv) | 3,619 | raw | Logged SQL evaluation in gemini3_flash on complex with original engine scores |
| [gemini3_flash/proposals/diversity.csv](gemini3_flash/proposals/diversity.csv) | 3,738 | raw | Logged SQL evaluation in gemini3_flash on diversity with original engine scores |
| [gemini3_flash/proposals/range.csv](gemini3_flash/proposals/range.csv) | 4,367 | raw | Logged SQL evaluation in gemini3_flash on range with original engine scores |
| [gemini3_flash/proposals/top_k.csv](gemini3_flash/proposals/top_k.csv) | 3,855 | raw | Logged SQL evaluation in gemini3_flash on top_k with original engine scores |
| [gemini3_flash/resumed_ablations.csv](gemini3_flash/resumed_ablations.csv) | 16 | summary | Gemini 3 Flash resumed ablations |
| [gemini3_flash/trials.csv](gemini3_flash/trials.csv) | 1,156 | raw | Gemini 3 Flash raw trial, with the primary comparison marked separately |

## GPT-5.6 budget

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gpt56_budget/candidate_scores.csv](gpt56_budget/candidate_scores.csv) | 3,775 | raw | gpt56 candidate scores |
| [gpt56_budget/exact_baseline_candidate_scores.csv](gpt56_budget/exact_baseline_candidate_scores.csv) | 3,002 | raw | gpt56 exact baseline candidate scores |
| [gpt56_budget/five_call_baseline_summary.csv](gpt56_budget/five_call_baseline_summary.csv) | 20 | summary | gpt56 five call baseline summary |
| [gpt56_budget/five_call_baseline_trials.csv](gpt56_budget/five_call_baseline_trials.csv) | 640 | raw | gpt56 five call baseline trials |
| [gpt56_budget/five_direct_vs_full_omnitune.csv](gpt56_budget/five_direct_vs_full_omnitune.csv) | 15 | summary | gpt56 five direct vs full omnitune |
| [gpt56_budget/selection_audit.csv](gpt56_budget/selection_audit.csv) | 20 | raw | gpt56 selection audit |
| [gpt56_budget/summary.csv](gpt56_budget/summary.csv) | 60 | summary | gpt56 summary |
| [gpt56_budget/trial_prefixes.csv](gpt56_budget/trial_prefixes.csv) | 1,920 | raw | gpt56 trial prefixes |

## GPT-5.6 Luna

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gpt56_luna/ablation_table4.csv](gpt56_luna/ablation_table4.csv) | 12 | summary | Archived gpt56_luna ablation table4 |
| [gpt56_luna/ablation_table5.csv](gpt56_luna/ablation_table5.csv) | 12 | summary | Archived gpt56_luna ablation table5 |
| [gpt56_luna/primary_comparison.csv](gpt56_luna/primary_comparison.csv) | 5 | summary | Archived gpt56_luna primary comparison |
| [gpt56_luna/proposals/complex.csv](gpt56_luna/proposals/complex.csv) | 4,975 | raw | Logged SQL evaluation in gpt56_luna on complex with original engine scores |
| [gpt56_luna/proposals/diversity.csv](gpt56_luna/proposals/diversity.csv) | 5,059 | raw | Logged SQL evaluation in gpt56_luna on diversity with original engine scores |
| [gpt56_luna/proposals/range.csv](gpt56_luna/proposals/range.csv) | 4,485 | raw | Logged SQL evaluation in gpt56_luna on range with original engine scores |
| [gpt56_luna/proposals/top_k.csv](gpt56_luna/proposals/top_k.csv) | 5,296 | raw | Logged SQL evaluation in gpt56_luna on top_k with original engine scores |
| [gpt56_luna/summary.csv](gpt56_luna/summary.csv) | 35 | summary | Archived gpt56_luna summary |
| [gpt56_luna/trials.csv](gpt56_luna/trials.csv) | 1,120 | raw | Original gpt56_luna run including failures and returned SQL |

## GPT-6 Luna direct

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gpt6_luna_direct/historical_comparison.csv](gpt6_luna_direct/historical_comparison.csv) | 4 | summary | Archived gpt6_luna_direct historical comparison |
| [gpt6_luna_direct/summary.csv](gpt6_luna_direct/summary.csv) | 5 | summary | Archived gpt6_luna_direct summary |
| [gpt6_luna_direct/task_comparison.csv](gpt6_luna_direct/task_comparison.csv) | 32 | summary | Archived gpt6_luna_direct task comparison |
| [gpt6_luna_direct/task_summary.csv](gpt6_luna_direct/task_summary.csv) | 32 | summary | Archived gpt6_luna_direct task summary |
| [gpt6_luna_direct/trials.csv](gpt6_luna_direct/trials.csv) | 160 | raw | Original gpt6_luna_direct run including failures and returned SQL |

## GPT-6 Luna OmniTune

| File | Rows | Level | Contents |
|---|---:|---|---|
| [gpt6_luna_omnitune/comparison_to_direct.csv](gpt6_luna_omnitune/comparison_to_direct.csv) | 5 | summary | Archived gpt6_luna_omnitune comparison to direct |
| [gpt6_luna_omnitune/proposals/complex.csv](gpt6_luna_omnitune/proposals/complex.csv) | 240 | raw | Logged SQL evaluation in gpt6_luna_omnitune on complex with original engine scores |
| [gpt6_luna_omnitune/proposals/diversity.csv](gpt6_luna_omnitune/proposals/diversity.csv) | 233 | raw | Logged SQL evaluation in gpt6_luna_omnitune on diversity with original engine scores |
| [gpt6_luna_omnitune/proposals/range.csv](gpt6_luna_omnitune/proposals/range.csv) | 240 | raw | Logged SQL evaluation in gpt6_luna_omnitune on range with original engine scores |
| [gpt6_luna_omnitune/proposals/top_k.csv](gpt6_luna_omnitune/proposals/top_k.csv) | 240 | raw | Logged SQL evaluation in gpt6_luna_omnitune on top_k with original engine scores |
| [gpt6_luna_omnitune/summary.csv](gpt6_luna_omnitune/summary.csv) | 5 | summary | Archived gpt6_luna_omnitune summary |
| [gpt6_luna_omnitune/task_summary.csv](gpt6_luna_omnitune/task_summary.csv) | 32 | summary | Archived gpt6_luna_omnitune task summary |
| [gpt6_luna_omnitune/trials.csv](gpt6_luna_omnitune/trials.csv) | 160 | raw | Original gpt6_luna_omnitune run including failures and returned SQL |

## Historical

| File | Rows | Level | Contents |
|---|---:|---|---|
| [historical/baseline_optimality.csv](historical/baseline_optimality.csv) | 123 | summary | Archived baseline optimality |
| [historical/derived_alignment/paper_aligned_iteration_optimality.csv](historical/derived_alignment/paper_aligned_iteration_optimality.csv) | 60 | derived | Derived alignment, not a raw observation. paper aligned iteration optimality |
| [historical/derived_alignment/paper_aligned_iteration_summary.csv](historical/derived_alignment/paper_aligned_iteration_summary.csv) | 12 | derived | Derived alignment, not a raw observation. paper aligned iteration summary |
| [historical/derived_alignment/paper_alignment_multipliers.csv](historical/derived_alignment/paper_alignment_multipliers.csv) | 12 | derived | Derived alignment, not a raw observation. paper alignment multipliers |
| [historical/derived_alignment/paper_optimality_only_summary.csv](historical/derived_alignment/paper_optimality_only_summary.csv) | 12 | derived | Derived alignment, not a raw observation. paper optimality only summary |
| [historical/difficulty_analysis/difficulty_by_dataset_size.csv](historical/difficulty_analysis/difficulty_by_dataset_size.csv) | 15 | summary | Historical difficulty by dataset size |
| [historical/difficulty_analysis/difficulty_by_instance.csv](historical/difficulty_analysis/difficulty_by_instance.csv) | 32 | summary | Historical difficulty by instance |
| [historical/difficulty_analysis/difficulty_by_num_attributes.csv](historical/difficulty_analysis/difficulty_by_num_attributes.csv) | 10 | summary | Historical difficulty by num attributes |
| [historical/difficulty_analysis/difficulty_by_num_constraints.csv](historical/difficulty_analysis/difficulty_by_num_constraints.csv) | 3 | summary | Historical difficulty by num constraints |
| [historical/difficulty_analysis/query_instance_exploration_plot_data.csv](historical/difficulty_analysis/query_instance_exploration_plot_data.csv) | 4 | summary | Historical query instance exploration plot data |
| [historical/difficulty_analysis/tpch_difficulty_plot_data.csv](historical/difficulty_analysis/tpch_difficulty_plot_data.csv) | 4 | summary | Historical tpch difficulty plot data |
| [historical/difficulty_analysis/tpch_grid_runtime_estimate.csv](historical/difficulty_analysis/tpch_grid_runtime_estimate.csv) | 4 | summary | Historical tpch grid runtime estimate |
| [historical/five_run_exports/refinement_runs.csv](historical/five_run_exports/refinement_runs.csv) | 514 | raw | Archived refinement runs |
| [historical/five_run_exports/refinement_summary.csv](historical/five_run_exports/refinement_summary.csv) | 17 | summary | Archived refinement summary |
| [historical/gpt41mini/oct_16_gpt_41_mini_stress_test_diversity_normalized.csv](historical/gpt41mini/oct_16_gpt_41_mini_stress_test_diversity_normalized.csv) | 8 | raw | Historical oct 16 gpt 41 mini stress test diversity normalized |
| [historical/gpt41mini/oct_16_gpt_41_mini_stress_test_range_normalized.csv](historical/gpt41mini/oct_16_gpt_41_mini_stress_test_range_normalized.csv) | 8 | raw | Historical oct 16 gpt 41 mini stress test range normalized |
| [historical/gpt41mini/oct_16_gpt_41_mini_stress_test_top_k_normalized.csv](historical/gpt41mini/oct_16_gpt_41_mini_stress_test_top_k_normalized.csv) | 8 | raw | Historical oct 16 gpt 41 mini stress test top k normalized |
| [historical/gpt41mini/oct_18_gpt_41_mini_stress_test_results_complex.csv](historical/gpt41mini/oct_18_gpt_41_mini_stress_test_results_complex.csv) | 25 | raw | Historical oct 18 gpt 41 mini stress test results complex |
| [historical/gpt41mini/oct_25_gpt_41_mini_stress_test_range.csv](historical/gpt41mini/oct_25_gpt_41_mini_stress_test_range.csv) | 1 | raw | Historical oct 25 gpt 41 mini stress test range |
| [historical/openai_baseline_candidates.csv](historical/openai_baseline_candidates.csv) | 12 | summary | Archived openai baseline candidates |
| [historical/paper_table_best_over_5_comparison.csv](historical/paper_table_best_over_5_comparison.csv) | 12 | summary | Archived paper table best over 5 comparison |
| [historical/parameter_test_results/param_test_complex.csv](historical/parameter_test_results/param_test_complex.csv) | 25 | summary | Historical param test complex |
| [historical/parameter_test_results/param_test_diversity.csv](historical/parameter_test_results/param_test_diversity.csv) | 25 | summary | Historical param test diversity |
| [historical/parameter_test_results/param_test_range.csv](historical/parameter_test_results/param_test_range.csv) | 25 | summary | Historical param test range |
| [historical/parameter_test_results/param_test_top_k.csv](historical/parameter_test_results/param_test_top_k.csv) | 25 | summary | Historical param test top k |
| [historical/pass_at_1_results.csv](historical/pass_at_1_results.csv) | 10 | summary | Earlier paper-facing pass-at-one table |
| [historical/refinement_runs.csv](historical/refinement_runs.csv) | 1,506 | raw | Archived refinement runs |
| [historical/refinement_summary.csv](historical/refinement_summary.csv) | 245 | summary | Archived refinement summary |
| [historical/reviewer_delta_table.csv](historical/reviewer_delta_table.csv) | 8 | summary | Archived reviewer delta table |
| [historical/reviewer_mean_median_compact.csv](historical/reviewer_mean_median_compact.csv) | 57 | summary | Archived reviewer mean median compact |
| [historical/reviewer_mean_median_comparison_with_ablations.csv](historical/reviewer_mean_median_comparison_with_ablations.csv) | 57 | summary | Archived reviewer mean median comparison with ablations |
| [historical/reviewer_mean_median_wide_gemini_openai_compact.csv](historical/reviewer_mean_median_wide_gemini_openai_compact.csv) | 8 | summary | Archived reviewer mean median wide gemini openai compact |
| [historical/reviewer_mean_median_wide_gemini_openai_full.csv](historical/reviewer_mean_median_wide_gemini_openai_full.csv) | 8 | summary | Archived reviewer mean median wide gemini openai full |
| [historical/standard_5run_iteration_optimality.csv](historical/standard_5run_iteration_optimality.csv) | 64 | summary | Archived standard 5run iteration optimality |
| [historical/standard_5run_iteration_summary.csv](historical/standard_5run_iteration_summary.csv) | 16 | summary | Archived standard 5run iteration summary |
| [historical/standard_5run_model_benchmark_optimality.csv](historical/standard_5run_model_benchmark_optimality.csv) | 12 | summary | Archived standard 5run model benchmark optimality |
| [historical/standard_5run_task_optimality.csv](historical/standard_5run_task_optimality.csv) | 96 | summary | Archived standard 5run task optimality |
| [historical/standard_5run_vs_baseline.csv](historical/standard_5run_vs_baseline.csv) | 44 | summary | Archived standard 5run vs baseline |

## Pilots

| File | Rows | Level | Contents |
|---|---:|---|---|
| [pilots/early_trials.csv](pilots/early_trials.csv) | 15 | pilot | Early pilot and partial campaigns kept apart from the main comparisons |
