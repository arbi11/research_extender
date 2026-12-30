# Can a learned geometry guide electromagnetic design?

**This first implementation can choose useful moves, but a direct linear model does better.** On 90 previously unseen C-core layouts, parallel transport on the learned representation gained 0.664 N per decision. A linear model of which cell left and which entered gained 0.840 N. The same JEPA encoder with ordinary vector differences gained 0.696 N. The study provides no evidence that adding parallel transport to this JEPA improves force optimization.

[Protocol frozen before FEMM](https://github.com/arbi11/research_extender/commit/5ce332cdfc267a620550e0279b0c8aca8cf38fc9) · [First score fingerprint](https://github.com/arbi11/research_extender/commit/97e3c1a62b5b9dc68767ddf5c7465468a6d86c05) · [All decisions in aggregate](results/navigation.csv) · [Per-seed results](results/seeds.csv)

## A test of navigation

We used the 200 new [Experiment 10](../exp10/README.md) layouts as a graph. Two are neighbors when moving exactly one iron cell converts one into the other. Both must be constructible by the original controller from reset. This need not be a single controller action. There were 238 undirected edges spanning 69 distinct exchanges. We scored both directions, including the reverse of each prescribed pair. The graph was built from masks alone. No additional solves were used.

At each layout with at least two options, select the largest positive predicted change or stay. Each start has equal weight. For three steps, exclude visited layouts, stop when no positive score remains and compare the endpoint with the starting force. No measurements are revealed to the decision rule along the way. The last column below removes the familiar swap in both directions and selects the 52 starts still offering at least two alternatives. Comparisons across columns involve different decision sets.

| Method | One step, 90 | Up to three, 90 | Other edits, one step, 52 |
| --- | ---: | ---: | ---: |
| Best available with hindsight | +1.316 N | +1.522 N | +1.803 N |
| Random encoder + transport | +0.919 N | +1.080 N | +1.433 N |
| Linear model of cell changes | +0.840 N | +0.994 N | +1.170 N |
| JEPA + straight differences | +0.696 N | +0.689 N | +0.978 N |
| JEPA + transport | +0.664 N | +0.686 N | +0.978 N |
| JEPA + unaligned tangent vectors | +0.533 N | +0.381 N | +0.786 N |
| Nonlinear kernel on cell occupancy | +0.486 N | +0.244 N | +0.253 N |

For the primary decision, the linear model improved 60 starts, left 19 unchanged and worsened 11. JEPA with transport improved 45, left 17 unchanged and worsened 28. On just the original directed move, JEPA with transport abstained 99 times. The linear model treats that fixed edit as having the same value everywhere and chose it 100 times. The field cutoff, which alone needs a measured baseline field, did better on those 100 particular pairs.

## How much confidence does the comparison deserve?

The 90 starts share only 13 [connected groups](results/graphs.json). The [component sensitivity analysis](results/components.csv) found that JEPA with transport lost to the linear model in nine groups and won in four. Leaving out any single group left it 0.008 to 0.265 N behind. Its comparison with straight differences was much closer. The random encoder's lead over the linear baseline reversed under some omissions. These are descriptive checks on correlated decisions.

The random encoder has untrained weights and a **trained** force-change regression. It tests whether a nonlinear representation and the regression can perform well without representation training. The learned transport model is seed-sensitive, with individual one-step gains of +0.622, +0.747 and −0.306 N. Predictions were averaged before decisions. Averages of per-seed gains will differ.

## What geometry was actually learned?

The [encoder](learn.py) maps 288 design cells to a unit vector in 64 dimensions. We fixed a sphere as the latent space. The encoder learns the positions and distances of layouts on it. The experiment does not establish intrinsic curvature of the discrete physical problem.

1. Exclude every evaluation mask from the 9,455 historical geometries and all 35,370 directed pretraining examples. Use 180-cell training endpoints from local refinement and Experiments 7, 8 and 9. Include one- to three-relocation proposals from Experiment 8's earlier pools. The evaluation examples come from the same neighborhoods, so this measures local transfer.
2. Train on the starting mask and signed changes to its cells. Predict the successor embedding produced by an exponential moving average teacher. Use variance and covariance penalties against collapse. Train 24 epochs with seeds 11, 23 and 47. Neither force nor measured fields are used in the primary embedding loss.
3. Fit a force-change ridge regression on 17,076 directed one-relocation edges among 778 measured training layouts. For unit vectors x and y, take the spherical logarithm of y at x to describe the proposed move. Transport that tangent vector along a shortest arc to the normalized mean m of the training embeddings. This expresses all moves at a common reference point. The [implementation](rank.py) checks tangency and length preservation.
4. Compare against direct differences, unaligned logarithms, the matched random initializations and raw mask differences with the same scale-adjusted penalty. The kernel baseline regresses force using exp(−relocations/4) and diagonal regularization 0.01. Only historical measurements enter the fits. The scored endpoints are available as masks. This is a search over known feasible alternatives.

The exact transport formula is

$$
P_{x\to m}(v)=v-\frac{\langle v,m\rangle}{1+\langle x,m\rangle}(x+m).
$$

The [transition diagnostic](diagnostics.json) is encouraging but incomplete. Across seeds, mean squared vector error was about 0.015 with the actual edit versus 0.486 with a zero edit. The known signed mask edit already determines the next layout. Good prediction of its embedding can coexist with poor force ranking. For the navigation task, the model encodes each available destination directly. The JEPA predictor serves as the training objective.

## Two exploratory follow-ups

**Magnetic fields.** After reviewing the first results we fine-tuned each encoder to reconstruct 630 cell-center field magnitudes on 395 earlier measured designs, also training from the original random weights. The evaluation masks still had no field inputs. Reusing the same test graph, JEPA plus field fine-tuning and transport yielded [0.286 N](field_results/navigation.csv). This reconstruction target did not improve our result. Training directly on marginal force is a separate hypothesis.

**Near the record.** In a [retrospective ranking check](elite.csv) we retrained all models from scratch excluding all 188 Experiment 7 challengers from both the measured training set and unlabeled pool. The reference design remained available. With 590 training labels, the linear model correctly predicted no challenger would improve on 73.79337 N. It ranked the closest challenger sixth. JEPA with transport predicted 116 improvements and ranked that challenger 124th. Its top choice produced 73.17536 N. All 188 were known to lose before this follow-up. This tests false positives around one strong design and cannot measure detection of a true new record.

## Next test

Prioritize a local model trained to rank **changes in force** relative to the linear cell baseline. Test whether the same relocation is worth doing in different surrounding geometries. Reserve entire starting families for evaluation. Include strong starting designs and matched alternatives with both signs of force change. Compare with the current linear baseline, direct JEPA differences, and an untrained control under identical candidate budgets. Keep solver verification before accepting a design.

## Replication and references

Follow the [reproduction commands](../exp10/reproduction.md). The full replay retrains the three primary and three near-record encoders plus the field variants. The optional --reuse-fits flag reuses primary and near-record weights. The program compares scores, paths, all summaries and diagnostics. CPU implementations may round differently across systems. Preserve discrepancies before investigating numerical drift. The [unit checks](test_geometry.py) include a spherical triangle whose transported vector rotates by 90 degrees.

Method references include [I-JEPA](https://arxiv.org/abs/2301.08243), [V-JEPA 2 and action-conditioned planning](https://arxiv.org/abs/2506.09985), and [closed forms on the sphere, Table 3](https://proceedings.neurips.cc/paper_files/paper/2020/file/cbf8710b43df3f2c1553e649403426df-Supplemental.pdf). This small C-core model was trained from scratch.
