# Experiment 7 · The 625 AT record holds on three meshes

**73.79337 N remains the best measured force on the original mesh.** The best new interior relocation reached 73.71489 N and the best new boundary relocation reached 73.11187 N. None of the 188 new designs reached 74 N or matched the incumbent. All designs used 180 iron cells.

The [previous refinement](../refine625/README.md) gained 0.05777 N by moving one cell. Its improvement persisted as we increased the air-gap resolution more than fourfold. The gain was 0.06127 N on the finest mesh. Absolute forces varied with resolution, so compare columns within a row.

| Nominal block size | Total triangles | Gap triangles | Prior design (N) | Record design (N) | Best new design (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.50 mm | 112,092 | 2,211 | 73.73560 | **73.79337** | 73.71489 |
| 0.10 mm | 204,076 | 4,618 | 73.71066 | **73.77113** | 73.68958 |
| 0.06 mm | 423,574 | 10,328 | 73.71869 | **73.77997** | 73.69747 |

At each setting, the meshes matched on node coordinates and element connectivity. Between the finer two meshes, the lead over the prior design changed by 0.00080 N. The lead over the strongest challenger changed by 0.00095 N. Both comparisons passed the [predeclared 0.01 N sensitivity check](protocol.md). These results establish stability of the ordering in this numerical test. Full convergence and physical validation remain open.

## What the search covered

The earlier generator removed cells at the iron boundary. This run also allowed removing an interior cell surrounded on four sides by iron, potentially creating a hole. Each design was reconstructed from reset using the original SeqTO-v3 controller within 75 moves.

Of 19,440 possible relocations, 972 would remove part of the initial brush, 17,943 lacked brush coverage and three failed a reachability bound. All remaining 522 had verified action paths. Removing 84 previously charged designs and five more historical layouts left 249 interior and 184 boundary choices. We measured 94 per group. **155 interior and 90 boundary choices remain untested** from this pool. A local optimum is unproven.

| Removal group | Best force | Median force | Shortfall from record | Best rank |
| --- | ---: | ---: | ---: | ---: |
| Interior | 73.71489 N | 72.75025 N | 0.07848 N | 1 |
| Boundary | 73.11187 N | 72.21812 N | 0.68150 N | 1 |

The strongest challenger moved (12, 23) to (14, 8) in zero-based coordinates. The strongest boundary design moved (13, 7) to (12, 5). Both groups started at the same incumbent. The boundary group had 89 prior exclusions, while the interior group had none. This comparison is conditional on selection and history.

## What the ranking revealed

We ranked each group using 80% predicted force percentile and 20% preference for lower magnetic flux density at the removed cell. This used the frozen imagination ensemble and the measured incumbent field. It required no new training. The first-ranked proposal was the strongest measured option in each group.

The five highest force-only boundary predictions all removed the same cell (2, 10). They produced only 68.70–68.89 N in FEMM. The five measured designs removing adjacent cell (3, 10) also fell below 69 N. Those ten designs account for all measured forces below 70 N. This is evidence of a localized ranking error. We have not identified its physical cause.

| Order within measured group | First interior | First boundary | Best of first five boundary |
| --- | ---: | ---: | ---: |
| Predicted force | 72.88028 N | 68.83185 N | 68.89395 N |
| Force and field | 73.71489 N | 73.11187 N | 73.11187 N |

The force-only top five in each original pool were all measured. The comparison of rankings is retrospective. Adding field information changed only two interior and three boundary selections at rank 94. The five displaced layouts lack fresh labels. This experiment cannot establish an advantage for the full 94-choice allocation or for other cores.

## Budget and records

The [frozen protocol and selections](https://github.com/arbi11/research_extender/tree/478dd0d7137c459a575686584ec98eaa693c2e08/experiments/seqto/exp7) preceded all new force measurements. Six initial solves, 188 fresh screens and six final solves used **200 additional FEMM executions**. This continuation uses earlier knowledge and a known starting design. Its cost excludes prior discovery and prediction work. The 12 checks include repeats and mesh variations. We count each execution. The runner initially encountered a port reuse error before call 3. It preserved both completed calls and assigned unique local ports thereafter. There were 200 charge records, 200 results and no repeated failed solves.

- [All calls](results/calls.csv) and [retention decision](results/decision.csv)
- [Group summaries](results/groups.csv), [paired mesh results](results/mesh.csv) and [ranking diagnostics](results/ranking.csv)
- [Replay instructions](reproduction.md) and [selection hashes](lock.json)

The private archive stores masks, paths, original inputs for the comparisons, models and selected solutions. The public ledger uses a within-run donor ID for each removal location.
