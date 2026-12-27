# Recovered Mistral paper exports

The two original CSVs are byte-identical exports from local historical commit
979221a0db36117906f1f4edadd5cc87ed78aa5d (December 5, 2025), found through the Git reflog.
See provenance.json
for the original paths, Git blob IDs and SHA-256 hashes.

Range averages eight saved scores to 87.4301967625%, which rounds to 87.43%.
Diversity averages eight saved scores to 95.2746879125%, which rounds to 95.27%.
Both exports mark all eight query returns successful under historical scoring.
These are recovered per-query return exports. They do not establish five repetitions
or support an estimated repeat SD.

Range corresponds to the October 12 campaign. Normalization uses the more precise
reference distances recorded in the export, and scores are not clipped to 1.
COMPASS1 contributes 1.605769222 and COMPASS2 contributes 1.209705379.
The later extraction uses rounded reference distances and clips at 1, giving 77.24%.
The historical COMPASS1 score 0.022 differs from the common rescore 0.22.
Recovering the paper aggregate does not validate historical feasibility.

Diversity uses the October 13 new-prompts results for seven queries and the
October 14 Students1 rerun. The latter has a revised constraint. This attribution
uses matching saved distances and the Students1 SQL, rather than relying solely
on the export filename. The earlier 72.52% summary used the October 12 campaign.
Campaign dates in per_query.csv are inferred from this evidence, rather than
independently verified execution timestamps.

per_query.csv transcribes the eight returned queries per class and the saved
scores. It deliberately leaves repeat empty. Mean values are calculated from
the saved per-query scores, with no invented trials or fitted multipliers.

Current Range and Diversity Mistral OmniTune CSV summaries use these exports. The archived PDFs show the earlier extraction.
Other series and the original observations.csv retain their source records.
Historical extraction tables, common-rescore search results and calibrated
audit tables remain separate and unchanged.
