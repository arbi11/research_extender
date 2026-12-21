# Experiment 10 · A field cutoff helps on average but discards many good moves

At 625 AT we tested [the Experiment 9 observation](../exp9/README.md) on 100 new pairs. We moved one iron cell from (14, 8) to (8, 23), fixing the other 179. The pre-move magnetic flux density at the source helped identify where large losses were possible. **Keep the cutoff as a warning.** A blanket veto would have rejected 21 successful moves.

[Protocol and analysis frozen before measurement](https://github.com/arbi11/research_extender/commit/5ce332cdfc267a620550e0279b0c8aca8cf38fc9) · [Pair ledger](results/pairs.csv) · [All statistics](results/report.json) · [Reproduction](reproduction.md)

## What happened

| Before removal | Improved | Lost | Mean change | Median change |
| --- | ---: | ---: | ---: | ---: |
| Below 1 T | 64 / 70 | 6 | +0.32972 N | +0.21462 N |
| At least 1 T | 21 / 30 | 9 | −0.12470 N | +0.29575 N |
| All pairs | 85 / 100 | 15 | +0.19340 N | +0.26849 N |

No ties. Both extremes exceeded the threshold. Pair 6 lost 2.76963 N at 1.232 T and pair 37 gained 1.93563 N at 1.019 T. The strongest endpoint was pair 84 after the move at 71.89767 N. The 73.79337 N original-mesh record stands.

| Decision | Final mean | Change across all 100 starts |
| --- | ---: | ---: |
| Keep the original | 65.89685 N | 0 N |
| Always move | 66.09024 N | +0.19340 N |
| Move only below 1 T | 66.12765 N | +0.23081 N |

The primary observed advantage over always moving was **+0.03741 N per starting layout**. This includes the 30 abstentions. The cutoff requires an existing field measurement. We ran both sides in every case to measure the cost of abstaining.

## Why the family mix matters

| Family | Wins below 1 T | Wins at or above 1 T | Mean change at or above 1 T |
| --- | ---: | ---: | ---: |
| A | 8 / 8 | 0 / 2 | −0.921 N |
| C | 7 / 10 | No cases | — |
| D | 16 / 16 | 21 / 24 | +0.228 N |
| E | 33 / 36 | 0 / 4 | −1.842 N |

The low-field win rate was higher in each of the three families with both categories. The specified weighted within-family difference was 41.22 percentage points (one-sided exact conditional p = 0.00000174 under exchangeability). This concerns win counts. A separate question is how much force a screening policy saves. A few losses change that answer dramatically.

In a [supplementary sensitivity check](sensitivity10.py), leaving out E changes the advantage from +0.03741 N to −0.06043 N. Holding sampled family weights fixed, the approximate design standard error is 0.04932 N and a rough 95% normal interval is −0.059 to +0.134 N. The calculation uses the within-family sample variance of paired policy differences with a finite-population correction. Small subgroups and rare large losses limit this approximation. There is insufficient evidence for a reliable average force advantage.

## Scope and accounting

From 2,352 unused pairs we drew 10 A, 10 C, 40 D and 40 E without replacement. Family B was exhausted. Sampling deliberately favored D and E based on previous data. Neither the 85% win rate nor the difference from Experiment 9's 91% should be interpreted as a change in performance on the same population. The 200 chosen layouts were distinct, excluded from prior history, and constructible from reset in at most 75 actions. All 200 FEMM 5 sessions produced complete results on the same mesh, with 56,457 nodes and 112,092 triangles. There were no retries or repeats. The tie band was ±0.00001 N. See the [protocol](protocol.md).

The [navigation study](../geometry/README.md) reuses the same measurements. Its 90 multi-choice starts answer a different question and cost zero additional solves.
