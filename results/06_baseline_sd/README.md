# Baseline comparisons with standard deviation whiskers

The **eight [by-query plots](by_query/)** follow the original baseline figures. Use the **[by-repeat plots](by_repeat/)** to describe variability across repeated runs. The original figures remain unchanged.

| Workload | Success across queries | Optimality across queries | Success across repeats | Optimality across repeats |
|---|---|---|---|---|
| Top-k | [PDF](by_query/success_top_k.pdf) | [PDF](by_query/optimality_top_k.pdf) | [PDF](by_repeat/success_top_k.pdf) | [PDF](by_repeat/optimality_top_k.pdf) |
| Range | [PDF](by_query/success_range.pdf) | [PDF](by_query/optimality_range.pdf) | [PDF](by_repeat/success_range.pdf) | [PDF](by_repeat/optimality_range.pdf) |
| Diversity | [PDF](by_query/success_diversity.pdf) | [PDF](by_query/optimality_diversity.pdf) | [PDF](by_repeat/success_diversity.pdf) | [PDF](by_repeat/optimality_diversity.pdf) |
| Complex | [PDF](by_query/success_complex.pdf) | [PDF](by_query/optimality_complex.pdf) | [PDF](by_repeat/success_complex.pdf) | [PDF](by_repeat/optimality_complex.pdf) |

Every vertical whisker extends one sample standard deviation above and below its mean. The sample variance uses n − 1. Endpoints can extend outside the score range of 0 to 1 because they describe spread around the mean. A flat cap means zero SD. An asterisk marks a single observation with no estimable SD.

- **Across queries** each bar summarizes eight queries. Each query contributes its success rate or its best available optimality score. GPT-5.6 Luna and Gemini 3 Flash have five trials per query, while Mistral Small 3.1 24B has one. The Random lines reproduce the earlier plot references. The lines at 1.0 are the legacy normalized benchmarks. See the direct competitor comparisons below for measured results.
- **Across repeats** each repeat contributes its average over eight queries. Each GPT and Gemini bar shows the mean and sample SD of those five averages. Failed runs contribute zero. Mistral has a single observation per query, so these bars have no repeat SD. The optimality bars here summarize average performance, which can differ from the best available scores above.
- **Data** come from the archived mean-optimality trial table. The GPT direct arms use the five-call baseline replay. Gemini uses the primary Range rerun. The historical Mistral outcomes retain their original scoring rules. Direct comparisons that recheck constraints use their own documented scores.

## Differences from the original figures

All 48 GPT and Gemini bars in the by-query plots reproduce their previous values to within 0.000001. Apart from rounding, the recovered Mistral trials differ from three historical OmniTune bars. We used the observed values so every whisker refers to the same observations as its bar.

| Mistral OmniTune measure | Previous bar | Recovered mean |
|---|---:|---:|
| Diversity success | 100% | 75% |
| Diversity optimality | 0.950 | 0.725 |
| Range optimality | 0.870 | 0.772 |

## Search and dedicated baselines

[Matched search budgets](search/matched_budgets.pdf) and [MCTS versus hill climbing through 100 evaluations](search/fixed_budgets.pdf) show sample SD across five seeds, each averaged over 32 tasks. The matched plot measures whether search visited a feasible candidate. Mistral uses one archived trajectory per task and its two heuristic comparisons use five seeds.

[Li on identical grids](competitors/li_skyline_grid_ps.pdf) · [Li on native domains](competitors/li_skyline.pdf) · [Shetiya on SQL intervals](competitors/shetiya_jaccard.pdf). These whiskers describe the spread of individual query runs, combining differences across queries and repeats. Li precision excludes empty skylines, while recall counts them as zero. Shetiya bars use only the strictly fair outcomes and the corresponding exact optima. Mistral has two fair outcomes on this comparison.

## Values behind each whisker

[Bar statistics](bar_statistics.csv) include the mean, sample SD, group size and endpoints. [Individual SD inputs](sd_inputs.csv) contain one row for every observation used to compute a bar. Group by figure, group and method. [Baseline observations](observations.csv) retain the 1,056 original query trials. Repeated appearances of a trial in different analyses do not constitute additional runs.
