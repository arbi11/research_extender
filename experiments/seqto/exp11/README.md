# Experiment 11 · What makes an iron relocation useful?

**The learned distance added little. Predicting the direction of the force change from the starting field was much more promising.** The four-way test was fixed ahead of scoring. The direction model was introduced after seeing the first results. Both studies replay archived FEMM solutions. They used zero additional solves and produced no new force record.

[Metric protocol](protocol.md) · [Direction follow-up](direction_plan.md) · [Transfer checks](stress_plan.md) · [Reproduction and portable scorer](reproduction.md)

## 1. Does the learned metric improve the choice of edit?

A simple linear model assigns a value to each cell. Moving iron subtracts the donor's value and adds the recipient's. A positive length can rescale this estimate. It can change which promising move looks best, but cannot make a negative score positive. Each method can keep the current layout when no candidate scores above zero.

We used 195 designs from Experiment 8, 200 from Experiment 9 and 200 from Experiment 10. Every design contained 180 iron cells and had an original-mesh force at 625 AT plus a 630-cell field. Each of five folds excluded a complete search family, its proposals and all training designs within one relocation of any measured test design. The [split fingerprints](folds.json) reproduce the remaining masks. JEPA pretraining also obeyed these exclusions. The previous study used a different training pool and fewer test starts.

The graph contains 1,398 distinct one-cell exchanges within families. Each of the 402 starts offering at least two choices gets one vote within its family. We give each family equal weight in the headline result. The comparison on other edits removes the familiar (14, 8) to (8, 23) relocation in both directions, leaving 326 starts.

| Distance applied to the same signed score | All edits | Other edits |
| --- | ---: | ---: |
| Raw occupancy, constant length | +0.7700 N | +0.8788 N |
| JEPA | +0.7386 N | +0.8366 N |
| Predicted field | +0.7590 N | +0.8671 N |
| Predicted field and force | +0.7747 N | +0.8857 N |

The primary contrast is **+0.00466 N**. The joint metric changed only 20 choices, with 10 better and 10 worse. Leaving out one family at a time gave differences from −0.00236 to +0.00851 N. Removing family C reversed the lead. A force-only distance gained 0.7754 N. Combining JEPA, field and force gained 0.7417 N. Directly using kernel-predicted force differences gained 0.6706 N. With hindsight, picking the strongest available neighbor or staying would have gained 1.1517 N.

[Main and control results](results/summary.csv) · [Per-family comparisons](results/families.csv) · [Rank correlations](results/correlations.csv) · [Numerical sensitivity](results/ties.csv)

### How the metric was learned

For the relaxed occupancy vector x, a single relocation is a vector u with one +1 and one −1. For each smooth response h, the local squared speed is the squared norm of its directional derivative. The Jacobian matrix J need never be materialized. For the joint model the metric is

$$
G(x)=0.05 I/2+0.475 (J_B(x)^T J_B(x)/s_B + J_F(x)^T J_F(x)/s_F).
$$

Here B is the predicted 630-vector of field magnitudes divided by the square root of 630, and F is predicted force. Each scale is the corresponding training mean squared speed. Field feature averaging is included in its scale. The positive identity term keeps the metric nondegenerate. We integrate speed along the same straight segment for each method using five-point Gauss–Legendre quadrature. Intermediate fractional cells serve only to evaluate a smooth model. This measures the length of a prescribed path. No shortest-path or intrinsic-curvature claim follows.

The [metric implementation](metric.py) uses kernel ridge regression, analytic field and force derivatives, and automatic differentiation for the 15 fresh unit-sphere JEPA encoders. The force regression for the common signed score fits raw edit differences. All normalizations use training observations. See the [frozen comparison](https://github.com/arbi11/research_extender/commit/5b1cd0d21436de85a8058ea7de2f60056e72157e) for the detailed settings.

Five, fifteen and thirty-one points gave the same main joint result. Machine-level ties affected some field-only and force-only control decisions. Using a 1e−10 score tolerance reproduced the original ordering at all three precisions. Averaging outcomes uniformly over tied choices reduced the joint advantage to approximately 0.00069 N. The primary conclusion is insensitive to this issue.

### Why closeness was a weak guide

Across the five families the mean Spearman correlation between **measured** field RMS change and absolute force change was +0.473. The learned field length correlated −0.179 with measured field change and −0.300 with absolute force change. This finding concerns our specific surrogate and training distribution.

In a [hindsight diagnostic](results/hindsight.csv), giving the linear model the correct sign while keeping its magnitude gave 0.914 N. Multiplying the original score by the true size of the force change gave only 0.672 N. Both use unavailable future information. This motivated a separate test of a signed prediction.

## 2. Can the starting field tell us which way to move?

For both changed cells, take a 3 × 3 neighborhood in the **starting layout**. Add the local iron indicators and squared magnetic flux densities to the cell difference. Fit a ridge model of signed force change on both directions of training exchanges. No field from a proposed destination is required. This extra information requires a solved starting design. The archived vector uses half precision and a 2 T cap. Squared magnitude serves as a model feature. It does not directly measure magnetic energy in nonlinear iron.

| Signed model inputs | Mean gain | Edge sign accuracy |
| --- | ---: | ---: |
| Cell difference | +0.770 N | 70.7% |
| Plus local iron | +0.614 N | 70.5% |
| Plus local field | +0.973 N | 79.4% |
| Plus local iron and field | **+1.050 N** | **81.8%** |

The combined model improved on the baseline in all five held-out families. It changed 191 choices, 151 for the better and 40 for the worse. It improved force on 334 starts, lost force on 42 and stayed on 26. Excluding the familiar swap, gain rose from 0.879 to 1.063 N. These are **exploratory** results. We designed this follow-up after viewing the main study and reused the same held-out graphs. An independent [implementation](replicate11.py) verified all 2,912 decisions across both graphs and all four methods.

[Signed model decisions in aggregate](results/direction.csv) · [Follow-up frozen before scoring](https://github.com/arbi11/research_extender/commit/779b8919397a401ac4107a179b55277d88f23d7b)

## 3. Does it transfer to other archived pools?

A separate fit used 523 measured training masks at 625 AT and 1,028 training edges. We jointly excluded all evaluation layouts and their one-relocation neighbors. One fit per method served all three excitations, using the baseline field measured at the given excitation. Here each eligible start has equal weight. The candidate sets differ across currents. The 277 starts cover 237 distinct geometries and cannot be pooled as independent observations.

| Excitation | Starts | Linear | Local iron and field | Hindsight best |
| --- | ---: | ---: | ---: | ---: |
| 625 AT | 88 | +0.385 N | +0.511 N | +0.586 N |
| 500 AT | 110 | +0.155 N | +0.321 N | +0.402 N |
| 375 AT | 79 | −0.065 N | +0.266 N | +0.393 N |

The median advantage over the linear baseline was zero in each pool. Dropping the five largest advantages still left positive differences of 0.060, 0.042 and 0.169 N, respectively. Each difference also remained positive after dropping any single connected component. At 375 AT, only 26 choices were better and 24 worse. Gains there depended on their size.

[Transfer results](results/stress.csv) · [Influence checks](results/influence.csv) · [Archive test plan](https://github.com/arbi11/research_extender/commit/54b2ef6a7f803d5caeef5fd56df9954cc82eba76)

### Near the incumbent

The combined model and field-only signed model both rejected all 188 known losing challengers to the 73.79337 N incumbent. This fit of the linear model marked four as improvements. Its training data differ from the previous pilot. The combined model ranked the best challenger eleventh. Since all challengers were already known to lose, this only checks false positives at one strong design. [Full ranking summary](results/elite.csv).

## Where to go next

Keep the linear baseline. The candidate for a new test is the source-field signed model. Fix its weights and give both methods the same legal candidates generated without seeing their forces. Measure first-choice force on previously unseen starts, count baseline field acquisition, and log each requested solution. A new search must still establish whether this transfers to better peak force.
