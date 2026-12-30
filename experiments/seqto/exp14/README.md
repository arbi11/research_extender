# Experiment 14 · Does magnetic field direction help choose where to move iron?

**At 625 AT the directional model gained 1.0073 N more per start than the matched scalar model.** It won seven of the eight disagreements. Two large repairs drove 76.4% of the difference. The best new design in the separate search reached **73.35566 N**, leaving the confirmed record at **73.79337 N**.

[Frozen protocol](https://github.com/arbi11/research_extender/commit/1255b5db010a9233105498274c8f64542fa93ef2) · [28 decisions](results/paired.csv) · [Predictions](results/predictions.csv) · [200 forces](results/calls.csv) · [Results](results/report.json) · [Replication](reproduction.md)

## What was measured

Each of 28 new designs had two iron cells we could remove and two empty cells we could fill. One vacancy had seven iron neighbors, the other eight. Call them the notch and the cavity. We crossed both donors with both vacancies, then measured all four edits, even the ones no model chose. Each result had 180 iron cells and a certified path of at most 75 controller actions. Models could stay for zero gain.

The comparison uses the same training pairs, geometry, magnitude features, regularization and menu. Direction adds features calculated from the two components of the parent field. The new ridge models trained on 865 neighboring pairs in both directions from 393 earlier layouts. We froze the discovery designs and model fingerprints before starting, and saved all decisions before analyzing any child. The [protocol](protocol.md) defines the sample, scores and confirmation rule.

All 28 starts count equally. Each gain compares a chosen design with its own starting force, which ranged from 29.03748 to 70.64941 N. A large repair can leave a weak design far below the record.

| Choice policy | Mean gain | Better / worse / stay | Best choice¹ | Gap to best¹ | Edit MAE² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Geometry alone | +3.9262 N | 16 / 7 / 5 | 8 | 4.0258 N | 4.2923 N |
| Geometry and field magnitude | +6.3345 N | 24 / 2 / 2 | 16 | 1.6175 N | 3.9337 N |
| Add field direction | **+7.3418 N** | **25 / 1 / 2** | **22** | **0.6102 N** | **3.3868 N** |
| Original Experiment 11 score | +4.5962 N | 19 / 5 / 4 | 12 | 3.3559 N | 4.3567 N |
| Experiment 13 stability veto | +3.7875 N | 16 / 2 / 10 | 12 | 4.1645 N | — |
| Best stable alternative | +3.7875 N | 16 / 2 / 10 | 12 | 4.1645 N | — |
| Best measured choice in hindsight | +7.9521 N | 26 / 0 / 2 | 28 | 0 N | — |

¹ Best among all four measured edits and staying, within 0.00001 N. The gap is mean regret. The hindsight row requires the outcomes and gives an upper bound for this menu.

² Mean absolute error on all 112 edit gains. The veto and fallback use the original scores. Ranking can work even where individual predictions are inaccurate.

## What direction changed

The two primary models chose identical actions on 20 starts, including both stays. The median advantage was zero. The mean stayed positive after deleting any one start, ranging from +0.5190 to +1.0548 N. Excluding both largest wins, starts 13 and 14, leaves +0.2561 N per remaining start. The four groups are small and deliberately selected. Their differences describe these starts only.

| Source and notch orientation | Starts | Scalar gain | Direction gain | Difference |
| --- | ---: | ---: | ---: | ---: |
| Near record geometry, row | 7 | +6.4834 | +6.8115 | +0.3281 |
| Near record geometry, column | 7 | +9.6845 | +12.7475 | +3.0630 |
| Broader pool, row | 7 | +7.7087 | +7.7087 | 0 |
| Broader pool, column | 7 | +1.4616 | +2.0996 | +0.6381 |

All entries are in newtons. Row means the notch opens along FEMM x, column along y.

- **Choosing where to add iron.** Three switches from filling a cavity to filling a notch with the same donor accounted for 84.5% of the total directional advantage. At start 13, moving the same cell to the cavity gained 0.02951 N. Filling the notch gained 14.22132 N. Both outcomes were measured.
- **Choosing where to take iron.** Five donor changes with the vacancy held fixed accounted for the rest. At start 28 the scalar choice lost 1.96261 N. The directional choice gained 1.41515 N.
- **Knowing when to stop.** At start 23, the strongest starting design, all four edits lost force. Both models took the same 3.23748 N loss. The model has no reliable stopping rule near the optimum.

Holding the donor fixed and then averaging over both donors, the notch beat the cavity on 13 of 14 row starts and 8 of 14 column starts. The mean advantages were 8.2249 and 6.1718 N respectively. The two sites are in different physical locations, so the comparison does not isolate neighbor count as a causal factor. The mean absolute difference between the two donors' notch advantages was 1.2416 N. The additive models predict zero for that interaction by construction.

## A simpler explanation worth testing

**Exploratory, chosen after seeing results.** Using the starting field only, take iron from the donor with the lower field magnitude and put it at the vacancy with the higher magnitude. Always move. The [field ranks](results/ranks.csv) suffice to reconstruct these choices. On these 28 menus the rule averaged +7.7984 N, found the best of five choices 25 times and lost twice. Against direction it had four wins, one loss and 23 ties. Start 4 accounted for 85.6% of its +0.4566 N mean edge. Deleting it lowers the edge to +0.0682 N.

On the strongest seven starts the directional model gained 0.7838 N, the rule 0.7728 N and scalar 0.2661 N. Those starts were selected retrospectively by initial force. The 43 distinct single relocations from the incumbent measured in Experiments 12 and 13 [all lost force](results/historical_singles.csv), even the best by 0.9880 N. These are selected historical neighbors. They do not cover every legal move.

**Interpretation.** Directional descriptors improved the matched learned model. The post hoc ranking rule makes it plausible that much of the information is already in field magnitude. More input features and a different effective regression capacity also change the fit. There is no evidence here of an intrinsic Riemannian metric, JEPA improvement or an ability to raise the peak force. A useful follow-up would freeze the simple rule before sampling new high-force starts and test a decision to stay when every move is risky.

## Record search and verification

The 200 shared calls comprised 28 parents, 112 edits, 56 separate proposals and four repeats. The search used an anchored regression with cell, pair, field and yoke features. Each design was fixed before any new measurement. Its training radius extended to five relocations. Long strip proposals were outside that radius. None of the 20 predicted record improvements materialized.

| Search group | Calls | Relocations | Best measured | Predicted records | Mean overprediction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Penalize weak support | 23 | 2 | 73.35566 N | 0 | 0.0830 N |
| Fitted score | 22 | 3 | 73.27063 N | 9 | 1.6839 N |
| Long strip changes | 11 | 6–9 | 72.91163 N | 11 | 4.7085 N |

Call 197 reproduced the incumbent. Calls 198–200 exactly reproduced calls 150, 146 and 179. The best fresh design fell 0.43771 N short of the record and 0.64434 N short of 74 N. All 196 discovery keys were unique and absent from 244,777 excluded keys. Reopening 200 native FEMM answers reproduced every armature force and 126,000 clipped, half-precision field magnitudes. All four repeated vector arrays matched byte for byte. The nominal 0.5 mm mesh and solver settings were fixed. These checks demonstrate repeatability on this model. Mesh convergence and physical validation remain open.

See the [exploratory analysis](results/diagnostics.json) and [readback checks](results/readback.json). The public repository contains code, locks and geometry-free numerical tables. The private archive retains the masks, paths, model inputs, fields and native solutions.
