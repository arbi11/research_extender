# Experiment 8 · Five starting geometries at 625 AT

**The best new design produced 73.38881 N.** It finished 0.40456 N (0.5482%) below the existing 73.79337 N record. No design reached 74 N. All five groups improved over their starting layouts and each group's best force repeated exactly. The existing benchmark was excluded from the new search.

## What happened in 200 FEMM calls

| Group | Policy | Start (N) | Best after 20 (N) | Best after 40 (N) | Gain (N) | Relocations from record |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | s1 | 72.65108 | 73.38881 | **73.38881** | +0.73773 | 2 |
| B | s0 | 71.14578 | 72.46696 | 72.86330 | +1.71752 | 3 |
| C | s2 | 70.33619 | 71.49879 | 72.65214 | +2.31595 | 2 |
| D | s1 | 68.86042 | 70.69153 | 71.84401 | +2.98359 | 6 |
| E | s0 | 68.29746 | 71.44558 | 72.26674 | +3.96927 | 7 |

Each group used one initial solve, two batches of 19 new refinements, and one independent repeat of its strongest result. The 195 search layouts were distinct. Five repeats used the same geometry as the corresponding best result in a fresh FEMM 5 session. All five matched both the original force to every recorded digit and the stored half-precision field. The repeat meshes matched the reference mesh by node coordinates and triangle connectivity.

Group A's first proposed move won at call 6 in selection order. The second batch improved B through E but left A ahead. The best second-round design in A reached 73.34615 N. The largest increase, +3.96927 N in E, came from the weakest start. Across five groups, the mean retained force rose from 70.25819 N to 71.89833 N and then 72.60300 N. These are descriptive means over selected starting points.

## Did the designs stay diverse?

| Stage | Mean pairwise relocations | Range | Mean relocations from record |
| --- | ---: | ---: | ---: |
| Start | 11.6 | 8–19 | 7.6 |
| Best after 20 calls each | 8.5 | 5–14 | 5.4 |
| Finalists | 6.5 | 4–11 | 4.0 |

The finalists grew more similar to each other and to the incumbent. All five moved closer to its geometry. Compare the ten pairs at each checkpoint in [distances.csv](results/distances.csv). A relocation moves one of 180 iron cells to an empty site. The count equals half the number of positions at which two masks differ. It does not measure connectivity or establish that the optimizer reached a unique basin.

## A recurring move, identified after the run

The first-ranked move in A shifted one cell from (14, 8) to (8, 23), the same move that had established the [previous record](../refine625/README.md) on another starting mask. Its measured gain here was 0.73773 N. Coordinates are zero-based row and column. The finalists for A and the earlier record differ by two relocations.

We searched all 195 new masks for exact pairs differing only by this exchange, excluding repeats. [Five pairs](results/pairs.csv) matched. The move increased force in all five, by 0.12061–0.73773 N with a median gain of 0.61370 N. Four pairs came from A and one from E. This is a retrospective observation on adaptively selected designs. Testing the move on fresh preselected geometries would help establish where it transfers.

## Search and controls

The frozen networks generated [10,000 imagined trajectories](results/imagination.csv). They ended at 1,329 distinct masks. Of 616 masks using the full 180 cells, 312 were in the combined exclusion history, leaving 304 eligible starts. Each chosen start appeared only once. We greedily selected the highest predicted force subject to at least eight relocations from any earlier selection. The first choice was three relocations from the incumbent.

Local search used the measured field of each group's leading parent. It screened 4,723 feasible proposals in wave one and 4,663 in wave two. There were 305 masks in both pools, giving 9,081 distinct proposals. The 80/20 force and low-field ranking, force-only picks, radius quotas and donor limits are specified in the [protocol](protocol.md). Each complete list was frozen before measuring it.

- [Starting points](starts_lock.json), [first round](wave1_lock.json), [second round](wave2_lock.json) and [confirmations](repeats_lock.json)
- [Every call](results/calls.csv), [candidate pools](results/pools.csv), [group results](results/groups.csv) and [decision](results/decision.csv)
- [Reproduction and transfer](reproduction.md)

Selection order is independent of parallel completion order. Each force uses the same 625 AT half model, original mesh, group 5 armature and integral 19. The field probe samples 630 centers, clips the magnitude at 2 T and stores the normalized field in half precision. Network rollouts, earlier training and historical experiments are outside these 200 additional solver executions. No cloud jobs, training updates or Experiment 6 labels were used.

The eight-cell separation favors diversity among candidates from existing policies. Two short search waves cover only a fraction of the reachable layouts. There is no paired control without separation or field ranking, no new mesh study, and no independent device. This run establishes neither a global optimum nor the superiority of any ranking strategy. The [previous mesh comparison](../exp7/README.md) remains the validation for the retained incumbent.
