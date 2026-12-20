# Can the rebuilt force predictor find better C-core designs?

[Reproduce on another machine](reproduction.md) · [Verification record](verification.md) · [Physics and model details](method.md) · [Adapt to another problem](transfer/README.md) · [Frozen protocol](protocol.md)

**Keep PPO as the default.** Using the final five evaluations for new designs increased mean force by 0.321% on the held-out designer. It won four of the nine primary comparisons and tied the rest. The [rule fixed before the new solver runs](protocol.md) required at least five wins. Median gain was zero. The three fresh checks provide one additional win, which does not count toward the primary threshold.

## Equal FEMM budgets

The [earlier trial](../prospective/README.md) could only choose among full designs that PPO had generated. Even perfect selection could only tie PPO on the nine s2 runs. Here we kept the best design seen in the first 195 ordinary PPO requests and **changed which designs could be tried next**.

From up to 16 promising incomplete layouts, we enumerated legal ways of reaching 180 iron cells. A frozen three-member force model scored the proposals and directed a second round of search. The primary strategy, called direct in the tables, checked the five highest predictions with FEMM 5. PPO requested its next five distinct layouts in the original order. Every arm paid for 200 distinct layouts including reset, intermediate states and cache hits. The endpoint was the highest measured force across all 200. The model used additional CPU time. No policy or predictor was retrained, and this experiment does not test a JEPA implementation.

| Comparisons with ordinary PPO | Wins | Ties | Losses | Mean paired gain |
|---|---:|---:|---:|---:|
| Held-out s2, primary | 4 | 5 | 0 | +0.321% |
| Fresh s2, one new seed across three excitations | 1 | 2 | 0 | +0.456% |
| Development s0 and s1 | 9 | 9 | 0 | +0.955% |

The percentage is calculated separately against PPO in each pair and then averaged. The tie tolerance is 0.00001 N. The s2 policy was held out of the predictor rebuild. The earlier PPO histories and scores were already known. The two development designers contributed training data. All use the same device, and streams can revisit the same layouts.

In the primary group PPO improved once on the best design it had seen by call 195. Direct selection did so four times. Correcting the predicted change using the parent layout's measured force gained 0.235% over PPO. Randomly drawing five from the same pool lost 0.031% against PPO. Direct selection gained **0.352% versus random**. This comparison isolates the final ranking step because the pool was already shaped by the model. The three positive-mean requirements passed. The win-count requirement failed.

[Paired runs](results/runs.csv) · [All comparisons](results/summary.csv) · [By excitation](results/excitation.csv)

## Where the gains came from

| Excitation | Primary wins out of 3 | Primary mean vs PPO | Fresh PPO | Fresh with completions | Fresh gain |
|---|---:|---:|---:|---:|---:|
| 375 AT | 3 | +0.409% | 38.048 N | 38.048 N | 0.000% |
| 500 AT | 1 | +0.555% | 55.731 N | 56.494 N | +1.369% |
| 625 AT | 0 | 0.000% | 73.736 N | 73.736 N | 0.000% |

The largest primary win at 500 ampere-turns (+1.664%) contributed over half the total percentage gain. The fresh 500 AT win was a different design. The fresh 375 AT check tied despite three earlier wins. One primary win at 375 AT rediscovered a PPO winner from another stream. The other three primary winners and the fresh winner had no exact mask match among the first 200 PPO requests of any of the 27 earlier runs.

**A limitation at 625 AT.** In a post-hoc check, all four s2 runs at this excitation selected the same five designs from pools of 208 to 268. They shared 178 of 180 iron cells. Any two differed at only two to four positions. The strongest of these five reached 73.176 N, below every matching PPO result, so the incumbent protected the score. At 375 and 500 AT the four runs tried 18 and 16 distinct direct proposals, respectively, out of 20 slots. These observations identify repetition. They cannot show how strong the unverified alternatives were.

A useful diagnostic would keep the highest prediction and vary the remaining four picks by how many iron positions they change. Compare that rule with the current top five and ordinary PPO using identical new streams. A different starting layout alone may provide little diversity. At 625 AT the same five final layouts came from three or four different starting layouts within each run.

[Reuse and cell differences](results/diversity.csv) · [Selection diagnostics](results/prediction_errors.csv)

## Integrity and cost

- We excluded 241,835 distinct historical masks from the source archives at any excitation, plus each run's own paid prefix. The search never filtered on PPO's final five requests. After the choices were fixed, we found zero overlap with those five in any corresponding candidate pool.
- The original movement rules reproduced all 30 prefixes, 10,024 legal completion paths covering 6,354 distinct masks, and 90 selections of five. We locked all 30 plans before verification. The model scored 10,504 layouts including the parents. Median search time was 7.75 seconds per run on CPU, excluding model loading and FEMM. Workers ran in parallel.
- The three completion arms produced 450 shortlist entries across the 30 runs. Accounting for repeats leaves 296 distinct pairs of geometry and excitation. There were 474 new solver executions, including 155 for fresh PPO generation, 27 for outstanding prefix labels and 292 for completion checks. Cache reuse reduced the physical work. Each strategy still paid separately for each of its choices.
- All 27 earlier PPO results matched the preceding trial. Each fresh greedy layout matched its reference, with a maximum force difference below 0.000002 N. Fourteen additional empty-cache solves reproduced every distinct final PPO and direct winner on s2 exactly. This checks repeatability under the same solver and mesh. It provides no independent estimate of discretization error.
- Prediction errors use the raw ensemble force on each selected occurrence, including repeats. The median absolute percentage error of 0.485% on the 45 primary direct picks is conditional on selection. The study did not measure every generated candidate.

[Solver accounting](results/accounting.csv) · [Independent reruns](results/confirmation.csv) · [Reproduction](reproduction.md)

**[Follow-up at 625 AT](../diversity625/README.md)** · Requiring six-cell separation increased coverage in eight fresh runs. All eight tied both PPO and direct ranking at 200 calls.

## Check this result

Run `python -I -B -S check_results.py` here for the public checks. The [rerun guide](reproduction.md) gives the exact code revision, private input checksums, offline command and pass conditions. The scientific screen failed by one win. Reproducing that outcome is a successful verification. A changed result needs investigation.

The [transfer example](transfer/README.md) applies the shared budget and candidate selection to a small scheduling problem. Use a separate protocol and fresh evaluation cases for a new scientific claim.
