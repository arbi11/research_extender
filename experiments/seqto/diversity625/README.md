# Geometric diversity at 625 AT

**Spreading out the five choices did not improve force.** Across eight fresh s2 runs, geometric selection tied the original top five and ordinary PPO eight times each. All methods kept a design already measured within the first 195 calls. Mean and median paired gain were both 0.000%. Keep the original method for this setting.

[Protocol fixed before solving](protocol.md) · [Locked plans](reference.json) · [Rerun instructions](reproduction.md) · [Earlier trial](../completions/README.md)

## What changed

The previous experiment selected the same five layouts in all four s2 runs at 625 ampere-turns. We kept the same frozen model, PPO policy and candidate generator. We changed how the final five solver calls were allocated.

Start with the highest predicted force. At each remaining slot choose the best prediction whose layout differs from every earlier pick in at least 12 positions. With 180 iron cells in every layout, this moves at least six cells. All 12 runs met the threshold without relaxation. The original ranking and the diverse method shared exactly one pick in each run.

## Results on fresh streams

| Metric | Original top five | Diverse five | Random five |
|---|---:|---:|---:|
| Distinct designs in 40 choices | 6 | 21 | 40 |
| Minimum differing positions within a shortlist | 2 | 12 | 2 |
| Mean differing positions within a shortlist | 2.800 | 18.925 | 32.800 |
| Strongest proposed design across the eight runs | 73.1757 N | 73.1757 N | 72.6883 N |
| Runs improving on the first 195 calls | 0 | 0 | 0 |
| Best force retained at 200 calls | 73.7356 N | 73.7356 N | 73.7356 N |

PPO also failed to improve in its final five calls. Six fresh streams reached 73.7356 N and two reached 73.4068 N before making the shortlists. Every arm finished with the same mean force of 73.6534 N. None surpassed the earlier record. The four historical replays also tied in every comparison of final force. They are separate from the eight fresh streams.

The protocol required a positive mean and more wins than losses against both ordinary PPO and the original top five. It failed both comparisons. The comparison is paired within one device and policy. Repeated geometries limit the amount of independent evidence.

[Paired scores](results/runs.csv) · [Comparisons](results/summary.csv) · [Geometric coverage](results/coverage.csv)

## What happened in the four changed slots?

The first-ranked proposal was the same mask in every fresh run. It measured **73.175657 N** and was the best of both shortlists in all eight. It fell 0.559945 N below the old record. Incumbent retention alone cannot explain the ties between the two selection methods. Even their best new proposals tied.

A post-hoc comparison drops the shared pick and asks how strong the best of each set of four was. Averaged over the eight fresh runs, the original four reached 73.1129 N and the four replacements reached 70.2490 N. The strongest replacement in any run reached 71.5405 N. The replacements had model ranks 19 through 157, with a median of 48.5. The spacing constraint skipped many strong predictions.

The 40 direct choices varied at five grid positions in total. The 40 diverse choices varied at 86. This measures how many locations switched between air and iron across the complete collection. Pairwise distances in the table measure differences between two designs within one shortlist.

## A constraint on the two weaker runs

One more post-hoc check replayed the original legal continuations on streams 20261228 and 20261229. The generator passed through the known 73.7356 N layout on at least six and seven parent paths respectively. The historical mask exclusion removed it before scoring. Both were valid paths to the known design, and neither run had already paid for that mask in its prefix. This check uses no new evaluations.

PPO could revisit archived layouts. Proposed completions had to be absent from the older source archives. That distinction matters when the objective is to recover the strongest known design. Removing the filter would only make the known layout eligible. Whether the predictor would select it is a different question. Recovering it would still leave the record intact.

For a stronger design, a useful next comparison would change which geometries are generated. For instance, begin from a strong paid layout and propose local material exchanges, subject to replay through the original legal controller. Compare those proposals with the existing search and the ordinary PPO tail at the same cost. Keep rediscovery and improvement above the record as separate outcomes. The measured ledger overlaps only 88 of the 1,136 distinct masks generated on fresh streams, so this trial cannot establish that the remaining designs are weaker.

[Post-hoc diagnostics](diagnostics.csv) · [Diagnostic code](diagnose.py)

## Verification and cost

The [protocol commit](https://github.com/arbi11/research_extender/commit/ea38f929109b1f787dfa1a2ac343ec19fc848659) preceded the new simulations. The [selection commit](https://github.com/arbi11/research_extender/commit/432bb775a96819864bb1e34de631355f7de70e7d) recorded the plans and choices by digest before requesting the new shortlist measurements.

- Replayed all 2,772 legal candidate paths, including 1,818 on fresh streams. The independent audit checked 48 arm budgets of 200 distinct requests. Each arm pays for its own cache hits. Overlap with PPO's next five was allowed. One fresh pool contained one of those requests.
- The eight separate rollout caches required 437 native executions for generation and missing prefix labels. Those covered 384 distinct layouts. After pooling the caches, 67 additional solves covered the remaining requested labels across all 12 cases.
- Three distinct designs accounted for all required final and proposal winners. Three independent empty-cache solves reproduced their forces exactly. Total physical work was 507 executions. The 1,089 distinct paid layouts include earlier cached measurements.
- Recomputing predictions for the four older streams on this runtime gave a maximum absolute score drift of 0.00005279 N. All earlier paths and selections, including the diverse choices, were unchanged. The historical replays retained the original stored predictions. The numerical discrepancy concerns model outputs. The physical confirmations agreed exactly.

[Budget ledger](results/costs.csv) · [Physical work](results/executions.csv)
