# One relocated cell raises the 625 AT C-core record

FEMM 5 measured **73.79336957 N** after moving one iron cell from (14, 8) to (8, 23), using zero-based row and column. The previous design produced 73.73560230 N. Both use 180 cells. Independent runs with empty solver caches returned the same two forces to all recorded digits. The measured gain is **0.05776727 N (0.07834%)** with the original mesh settings.

## What produced the gain

We replayed the Experiment 4 imagination strategy with frozen weights. A policy chose moves from predicted fields, with the original controller enforcing the geometry rules. A three-member ensemble ranked 190 distinct endpoints from 1,000 plays. The first-ranked endpoint recovered the previous record. We charged the ten shortlisted endpoints at their archived 625 AT measurements.

We then searched layouts that relocate one to three cells. Each had to admit a complete construction from reset, with at most 75 legal moves. The winner has a 48-move path. We excluded 243,412 layouts from available prior records across all excitations. The two searches covered 7,459 and 10,250 eligible layouts with 3,470 in common, or 14,239 distinct local proposals. Independent controller checks replayed 907,802 moves across the two sets of legal paths before historical filtering.

| Stage | Charged positions | New FEMM solves | Best in stage (N) | Best retained (N) |
| --- | --- | ---: | ---: | ---: |
| Recover prior design | 1–10 | 0 | 73.73560230 | 73.73560230 |
| Explore nearby layouts | 11–110 | 100 | 73.79336957 | 73.79336957 |
| Recenter and correct prediction errors | 111–200 | 90 | 73.51629378 | 73.79336957 |

**The first-ranked refinement won at position 11.** The first five choices used predicted force alone. The quota for changes at the inner bend came afterwards. The network estimated 72.9374 N for the old layout and 73.2560 N for the winner. It got the direction right but overestimated the size of the gain. Its second choice measured only 69.0557 N despite a prediction of 73.2125 N.

The first pass evaluated 52 one-cell, 28 two-cell and 20 three-cell relocations. The second pass centered on the winner and fit a linear ridge correction using only first-pass errors and the known anchor error. It tested 34, 21 and 35 layouts respectively. Only one of the 190 new layouts beat the old record. The correction yielded no further gain.

## Scope and audit trail

The budget counts 200 distinct requests, including ten cache hits. Two additional empty-cache checks after selection brought the count of actual FEMM executions to 192. These checks could not introduce a new candidate. Positions denote the frozen ranking within batches, independent of parallel worker finish order. The earlier 195+5 experiment used a different allocation. This run reused a known successful seed and prior geometric observations. It establishes a new numerical best in this setup. It leaves the recovery rate on fresh seeds, mesh sensitivity, physical accuracy and global optimality open.

- [Frozen protocol](protocol.md) and the selection fingerprints for [pass one](lock1.json) and [pass two](lock2.json)
- [All 200 charged positions](results/calls.csv), [stage summary](results/summary.csv) and [independent confirmations](results/checks.csv)
- [Reproduction and transfer](reproduction.md), including checks that run without private inputs

The private archive contains both models, solutions, occupancy masks, action sequences, predictions, force records and solver logs. A full native rerun also needs the original private offline kit. The public tables omit the exact layouts and training assets.
