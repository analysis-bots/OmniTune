# OmniTune competitor comparisons

[Overall comparison across 32 queries](overall/) · [All results](../README.md) · [CSV index](../index.csv) · [Li data](li/) · [Shetiya data](shetiya/) · [MCTS data](mcts/) · [PDF plots](plots/)

[Li skyline](plots/06a_li_skyline.pdf) · [Shetiya Jaccard](plots/06b_shetiya_jaccard.pdf) · [Search through 100 evaluations](plots/06c_mcts_100.pdf) · [Matched budgets](plots/06d_mcts_matched.pdf)

**Mistral Small 3.1 24B** contributed one verified historical trajectory for each of the 32 queries. We recovered 447 SQL evaluations from the paper campaigns and rescored them. Those logs do not contain a seed or an explicit final response. The skyline, reconstructed Range return, and best candidate visited measure different outcomes. The GPT-5.6 Luna and Gemini 3 Flash campaigns have five repeats per query. There were no new model calls.

## 1. Li et al. on Diversity

We ran [Li et al.’s provenance search](https://github.com/JinyangLi01/Query_refinement/blob/6ccd39e824732465900c4a3b44b82fd5e8c3595a/Algorithm/ProvenanceSearchValues_8_20230119.py) on eight queries. We replayed OmniTune’s skyline from logged proposals and checked all 273 region winners against the saved records. We evaluated the feasible part of each skyline against the authors’ set of minimal refinements.

| Model | Nonempty skylines | Mean precision | Mean recall | Mean Hausdorff distance |
|---|---:|---:|---:|---:|
| GPT-5.6 Luna | 39/40 | 64.10% | 20.06% | 0.775 |
| Gemini 3 Flash | 39/40 | 70.51% | 21.08% | 0.775 |
| Mistral Small 3.1 24B | 6/8 | 50.00% | 3.42% | 0.709 |

Precision measures the fraction of returned points that are also in Li’s set. Recall measures the fraction of Li’s set recovered. Both are averaged over runs. Empty skylines contribute zero recall. Precision and Hausdorff distance are undefined for empty sets and excluded from those means. Lower Hausdorff distance indicates closer sets. We used the maximum coordinate difference between normalized edit vectors and the symmetric finite-set Hausdorff distance.

Li’s implementation returned 81 points. Independent enumeration over the integer domains found 83, with 80 in common and complete agreement on five queries. Only 40 of the 81 points are expressible on OmniTune’s coarser grids. Against independent enumeration restricted to those grids, recall reached 24.93%, 27.17% and 7.76%, respectively. Even on the same grids, OmniTune recovered a small fraction of the full set.

[Per-run results](li/trials.csv) · [Native reference audit](li/references.csv) · [Grid sensitivity](li/summary_grid.csv)

### Direct comparison on identical predicate grids

We also reran the authors’ solver using the exact predicate values available to OmniTune. Four tasks required an order-preserving recoding. Every admissible threshold selected the same rows before and after recoding. The solver found 57 of the 59 independently enumerated minimal refinements. Compared with the 57 returned by the solver, the mean precision, recall and Hausdorff distances were as follows.

| Model | Precision | Recall | Hausdorff distance |
|---|---:|---:|---:|
| GPT-5.6 Luna | 89.74% | 25.65% | 0.770 |
| Gemini 3 Flash | 91.03% | 27.48% | 0.770 |
| Mistral Small 3.1 24B | 66.67% | 7.76% | 0.709 |

OmniTune matched at least one of Li’s points on 35/40 GPT-5.6 runs, 38/40 Gemini 3 runs and 4/8 Mistral runs. It recovered the entire set on 5/40, 5/40 and 0/8 runs, respectively.

[Matched-grid plot](plots/06a_li_matched_grid.pdf) · [Direct matched-grid comparisons](li/trials_grid_ps.csv)

## 2. Shetiya et al. on Range

We ran [the authors’ weighted fair-range solver](https://github.com/surajshetiya/fairness-range-queries-icde-2022/blob/1a4d4bf4878ad186699c1f9da972f038c641a9b2/fairness_1d_weighted.cpp). Five of eight rank intervals selected only some rows with an identical boundary value. A SQL interval cannot make that distinction. We therefore also enumerated 1,723,807,282 SQL intervals with tied values kept together. The exact optimum averaged 0.6848 across the eight tasks. All three directly expressible author outputs attained their respective SQL optima.

| Model | Strictly fair outputs | Mean Jaccard | Exact SQL optimum on the same fair cases | Fair after offline reselection |
|---|---:|---:|---:|---:|
| GPT-5.6 Luna | 36/40 | 0.5036 | 0.6927 | 37/40 |
| Gemini 3 Flash | 34/40 | 0.5448 | 0.6929 | 37/40 |
| Mistral Small 3.1 24B | 2/8 | 0.4338 | 0.6745 | 5/8 |
| Gemini 2.5 Flash-Lite | 35/40 | 0.4803 | 0.6735 | 35/40 |

Jaccard is the overlap between the original and refined row-ID sets divided by their union. We require a nonempty output and enforce the weighted disparity limit without additional tolerance. Both means in each row use the same fair cases. They cannot be used to rank models with different failure patterns. No outcome reached the unrestricted SQL optimum. The archived endpoint grids restrict the achievable optimum on all eight tasks.

For Mistral we inferred the selected SQL from each saved refinement table using the historical scores. The historical score scale differs from the strict test. For example, Texas payroll 1 had disparity 2,321 against a limit of 2,000. Offline selection of the best strictly fair candidate already visited recovered three more Mistral tasks. This sensitivity check does not change the original result.

[All exact reference outputs](shetiya/optimal_outputs.csv) · [Directly comparable subset](shetiya/author_matched.csv) · [All outcomes](shetiya/trials.csv) · [Reselection](shetiya/offline_trials.csv)

## 3. Monte Carlo tree search

At **100 evaluations per run**, MCTS found a feasible candidate in **152/160** runs (95.00%). Hill climbing reached **151/160** (94.38%). The difference was one run. MCTS succeeded on all 40 runs in each of Top-k, Range and Complex and on 32/40 Diversity runs. Comparing feasibility first and refinement distance second, hill climbing won 88 pairs, MCTS won 38, and 34 tied. One hundred evaluations measure the two local heuristics only.

| Evaluations | MCTS | Hill climbing |
|---:|---:|---:|
| 5 | 75/160 | 66/160 |
| 10 | 108/160 | 109/160 |
| 25 | 132/160 | 131/160 |
| 50 | 143/160 | 143/160 |
| 100 | 152/160 | 151/160 |

Each method used the same 32 tasks and five seeds (20261001–20261005). Search began from the original query as free setup. MCTS splits the largest remaining predicate domain in two, chooses children using UCT, samples an unseen assignment in the chosen region, and updates ancestor rewards. The exploration bonus is √(2 ln(parent visits) / child visits). A feasible result earns 0.5 + 0.5/(1 + distance). Other results earn 0.5 × max(0, 1 − mean violation). Each hill-climbing step changes one predicate, with a random restart after five misses. Repeated hill proposals count against the budget. The first 25 steps of every hill trajectory matched the prior archive.

### Equal evaluation counts with OmniTune

Here success means that at least one candidate in the recorded search was feasible under the shared benchmark scorer. This permits a comparison even when an explicit final answer is unavailable. Each heuristic stopped at the number of proposals OmniTune scored on the corresponding task and run. We used all recorded attempts, including invalid proposals. The archived OmniTune campaigns have no 100-evaluation run.

| Model | Evaluations per run | OmniTune | MCTS | Hill climbing |
|---|---:|---:|---:|---:|
| GPT-5.6 Luna | 10–25 | 156/160 (97.50%) | 120/160 (75.00%) | 117/160 (73.13%) |
| Gemini 3 Flash | 10–25 | 142/160 (88.75%) | 130/160 (81.25%) | 123/160 (76.88%) |
| Mistral Small 3.1 24B | 7–25 | 26/32 (81.25%) | 117/160 (73.13%) | 114/160 (71.25%) |

Mistral found a feasible candidate in 8/8 Top-k, 4/8 Range, 6/8 Diversity and 8/8 Complex tasks. The shared scorer rejected 39 of 447 proposals as outside the current domain or query shape. For each task we averaged five heuristic seeds at that task’s historical evaluation count. The 8.13 percentage point difference from MCTS is descriptive. Mistral has one trajectory per task. On Range alone MCTS did better, with 34/40 successes.

For the two five-repeat campaigns the separate returned-SQL counts are 156/160 and 140/160, respectively. On Gemini two runs visited a feasible candidate but returned an infeasible result. The heuristic comparisons use the standard family thresholds, whereas the preceding Shetiya comparison uses strict fairness with all SQL intervals. Their Range numbers answer different questions.

[All Mistral proposals](mcts/mistral_candidates.csv) · [One row per task](mcts/mistral_task_pairs.csv) · [Heuristic seeds at Mistral budgets](mcts/mistral_budget_heuristics.csv) · [100-step comparisons](mcts/paired_100.csv) · [All budget points](mcts/success_by_evaluation.csv)

## Selection and interpretation

We used the historical Mistral campaigns for October 11 (Top-k), October 12 (Range and Diversity) and October 14 (Complex parts 1 and 2). For Diversity Students1 we used the October 14 campaign because the October 12 scores used an earlier constraint definition. We identified the saved trajectories using the refinement tables rather than combining retries. The two recorded COMPAS2 candidates in its first Diversity region count as two evaluations. Empty regions add no evaluated candidates.

The p-values in the five-repeat comparison tables use unadjusted two-sided sign flips over 32 task-level paired differences. The success test for the selected return is separate from the test for whether a feasible candidate was visited. No repeat-level significance claim is made for the Mistral comparison.


### Data guide

- [MCTS trajectories](mcts/mcts_trials.csv) and [all rollout scores](mcts/mcts_steps.csv) use the same task and seed identifiers as [hill climbing](mcts/hill100_steps.csv). The first 25, 50 and 100 evaluations are nested prefixes.
- [Five-repeat pairs](mcts/matched_trials.csv) distinguish the returned SQL from the best candidate visited. [Mistral pairs](mcts/mistral_task_pairs.csv) count successes across five heuristic seeds per historical task. Missing Mistral seeds are intentional.
- For Li, the suffixes `_grid_ps`, `_grid` and `_enumerated` mean the authors' matched-grid solver, independent grid enumeration and independent native-domain enumeration. The default tables compare with the authors' native solver. In trial files, `internal_replay` is the reconstructed OmniTune skyline and `li_order` uses the predicate-wise order on all feasible visited assignments.
- The [Range outcomes](shetiya/trials.csv) and [strict offline choices](shetiya/offline_trials.csv) are alternate analyses of the same trajectories. The [author comparison](shetiya/author_matched.csv) includes only tasks for which the original rank answer maps directly to SQL.
