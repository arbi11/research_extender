# Experiment 9 · Does moving one iron cell reliably improve force?

**91 wins, 9 losses and 0 ties in 100 previously unmeasured pairs.** At 625 AT, moving the iron cell at (14, 8) to (8, 23) increased mean force from 66.08672 to 66.43965 N. The other 179 iron cells stayed fixed within each pair. The move is worth trying early. Keep the original layout until a solver confirms an improvement.

[Experiment 8](../exp8/README.md) suggested this move in five favorable comparisons identified after measurement. We excluded all five and froze the [protocol, sample fingerprints and measurement code](https://github.com/arbi11/research_extender/commit/9fd52184cc7e350ee4b4a46ee2aa96d874bcdfcd) before evaluating either side of these 100 pairs.

## How much did force change?

| Paired outcome | Result |
| --- | ---: |
| Mean after minus before | +0.35293 N |
| Median | +0.28274 N |
| Above +0.01 N | 91 |
| Above +0.1 N | 79 |
| Largest gain, pair 46 | 55.58200 → 57.83964 N (+2.25763 N) |
| Largest loss, pair 65 | 61.09278 → 59.28176 N (−1.81102 N) |
| Strongest design, pair 37 after | 72.92308 N |

The nine losses refute the claim that the move always helps. The prior [73.79337 N record](../refine625/README.md) stands. This test sampled broadly to measure the effect of one prescribed edit. It did not optimize for peak force.

## Where did the move fail?

Each family is defined by the nearest Experiment 8 starting geometry, ignoring the two cells in question. The [family data](results/groups.csv) show that D and E account for eight of the nine losses. Most designs in both families improved, yet a few large losses erased much of the benefit. Family B contains only one eligible pair.

| Family | Eligible | Improved / tested | Mean change |
| --- | ---: | ---: | ---: |
| A | 607 | 25 / 25 | +0.647 N |
| B | 1 | 1 / 1 | +0.237 N |
| C | 942 | 37 / 38 | +0.464 N |
| D | 401 | 13 / 16 | +0.046 N |
| E | 501 | 15 / 20 | +0.027 N |

We also counted iron in the eight positions around the cell being removed, including diagonals. The three losses in the five-neighbor group outweighed ten gains. All 13 of these layouts belong to D, so the data cannot separate the effect of crowding from the wider design in that group.

| Iron neighbors at source | Improved / tested | Mean change |
| --- | ---: | ---: |
| 3 | 39 / 40 | +0.526 N |
| 4 | 42 / 47 | +0.313 N |
| 5 | 10 / 13 | −0.036 N |

At the destination, 81 of 89 pairs improved with two iron cells sharing an edge and 10 of 11 with three. See [both neighborhood summaries](results/neighbors.csv). These comparisons are descriptive.

### Exploratory observation for a future test

After viewing these results, we split the pairs at a pre-move magnetic flux density of 1 T in the source cell. Below 1 T, 86 of 89 improved (mean +0.455 N). At or above 1 T, 5 of 11 improved (mean −0.473 N). All 11 high-field cases came from D or E. The cutoff was chosen after measurement and needs an independent test. The field sample at the cell center cannot tell us directly how much force that cell contributes. [Recalculate this split](explore9.py) from the public ledger.

## What the sample represents

The two Experiment 8 pools supplied 9,081 distinct proposals. Orienting the two sites and merging duplicates gave 3,731 pairs. Excluding pairs with either layout in the history of 243,985 designs left 3,645. We found legal construction paths for both sides of 2,452 pairs under the 75-move controller. The constructive search may miss other legal designs. We sampled within families without replacement using seed 2026122009. No force or field value entered sampling. The original pools reflect the earlier search.

Weighting by eligible family sizes gives an [estimated win rate](results/weighted.csv) of 90.81% and mean gain of 0.35129 N across those 2,452 pairs. The conservative 95% interval for the win rate is 69.41% to 98.16%. It combines simultaneous exact hypergeometric bounds for the four partially sampled families. This describes sampling uncertainty in this finite pool. Transfer to other geometries, meshes and currents remains untested.

## Budget and audit

We used exactly 200 distinct FEMM 5 solves, one per layout. No cached measurements, retries or repeats. Each pair uses the same 625 AT half model, 180 iron cells and original 0.5 mm nominal mesh. All solutions shared 56,457 nodes and 112,092 triangles, with matching coordinates and connectivity. We measured the negative of integral 19 on armature group 5. The tie band was ±0.00001 N. This comparison threshold does not measure numerical uncertainty.

- [100 pairs with force, legal path length, neighbors and field samples](results/pairs.csv)
- [Overall results](results/overall.csv) and [record comparison](results/decision.csv)
- [Study design](protocol.md) and [reproduction instructions](reproduction.md)

Coordinates are zero-based (row, column). Pair numbers are independent of call order. The donor and recipient field columns give the pre-move magnitude in tesla, sampled at each cell center and decoded from a half-precision grid capped at 2 T. The numerical archive retains all models and full field solutions privately.
