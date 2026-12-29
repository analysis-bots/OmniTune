# Baseline comparisons with standard deviation whiskers

These PDFs preserve the earlier extraction. The [current CSV](../00_benchmarks/figure_values/current_baselines.csv) uses recovered paper values for Mistral OmniTune Range and Diversity. The differences are documented below.

| Workload | Success across queries | Optimality across queries | Success across repeats | Optimality across repeats |
|---|---|---|---|---|
| Top-k | [PDF](by_query/success_top_k.pdf) | [PDF](by_query/optimality_top_k.pdf) | [PDF](by_repeat/success_top_k.pdf) | [PDF](by_repeat/optimality_top_k.pdf) |
| Range | [PDF](by_query/success_range.pdf) | [PDF](by_query/optimality_range.pdf) | [PDF](by_repeat/success_range.pdf) | [PDF](by_repeat/optimality_range.pdf) |
| Diversity | [PDF](by_query/success_diversity.pdf) | [PDF](by_query/optimality_diversity.pdf) | [PDF](by_repeat/success_diversity.pdf) | [PDF](by_repeat/optimality_diversity.pdf) |
| Complex | [PDF](by_query/success_complex.pdf) | [PDF](by_query/optimality_complex.pdf) | [PDF](by_repeat/success_complex.pdf) | [PDF](by_repeat/optimality_complex.pdf) |

Every vertical whisker extends one sample standard deviation above and below its mean. The sample variance uses n − 1. Endpoints can extend outside the score range of 0 to 1 because they describe spread around the mean. A flat cap means zero SD. An asterisk marks unavailable repeat SD; it does not establish a repetition count.

- **Across queries** each bar summarizes eight queries. Each query contributes its success rate or its best available optimality score. GPT-5.6 Luna and Gemini 3 Flash have five trials per query, while Mistral Small 3.1 24B has one. The Random lines reproduce the earlier plot references. The lines at 1.0 are the legacy normalized benchmarks. See the direct competitor comparisons below for measured results.
- **Across repeats** each repeat contributes its average over eight queries. Each GPT and Gemini bar shows the mean and sample SD of those five averages. Failed runs contribute zero. Mistral has a single observation per query, so these bars have no repeat SD. The optimality bars here summarize average performance, which can differ from the best available scores above.
- **Data** come from the archived mean-optimality trial table. The GPT direct arms use the five-call baseline replay. Gemini uses the primary Range rerun. The historical Mistral outcomes retain their original scoring rules. Direct comparisons that recheck constraints use their own documented scores.

## Reading the Mistral results

Current Mistral OmniTune Range and Diversity CSV entries use the
[recovered paper exports](../00_benchmarks/mistral_paper_recovered/), giving
87.43% and 95.27% optimality and eight historically successful returns per class.
Range uses unclipped normalized scores and precise reference distances.
Diversity includes the October 14 Students1 rerun alongside seven October 13
new-prompts records. Their repetition counts remain unverified.
The query-level SD in the CSV measures variation across the eight exported scores.
Rows marked `historical_export_aggregate` carry the class average and leave
repeat count and repeat SD blank.

The unchanged observations.csv preserves the earlier recovered series, which
gave 77.24% Range and 72.52% Diversity, with six Diversity successes.
It no longer supplies the four updated Mistral Range/Diversity OmniTune cells.
Use the new per_query.csv and the source_basis column in bar_statistics.csv
for those cells. sd_inputs.csv includes their eight query scores but contains
no invented repeat-level observations.

Historical reviewer summaries that assume deterministic repetitions and zero SD
are audit records, not evidence of measured repeat variability. The historical
derived_alignment tables also remain audit-only.

## Search and dedicated baselines

[Matched search budgets](search/matched_budgets.pdf) and [MCTS versus hill climbing through 100 evaluations](search/fixed_budgets.pdf) show sample SD across five seeds, each averaged over 32 tasks. The matched plot measures whether search visited a feasible candidate. Mistral uses one archived trajectory per task and its two heuristic comparisons use five seeds.

[Li on identical grids](competitors/li_skyline_grid_ps.pdf) · [Li on native domains](competitors/li_skyline.pdf) · [Shetiya on SQL intervals](competitors/shetiya_jaccard.pdf). These whiskers describe the spread of individual query runs, combining differences across queries and repeats. Li precision excludes empty skylines, while recall counts them as zero. Shetiya bars use only the strictly fair outcomes and the corresponding exact optima. Mistral has two fair outcomes on this comparison.

## Values behind each whisker

[Bar statistics](bar_statistics.csv) include the mean, sample SD, group size and endpoints. [Individual SD inputs](sd_inputs.csv) list the individual observations available for estimating SD. Group by figure, group and method. [Baseline observations](observations.csv) retain the 1,056 original query trials. Repeated appearances of a trial in different analyses do not constitute additional runs.
