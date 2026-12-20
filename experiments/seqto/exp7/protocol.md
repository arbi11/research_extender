# Experiment 7 · Can one more cell relocation beat 73.79337 N?

20 December 2026. Frozen before measuring new forces. This is a continuation from a [known 625 AT design](../refine625/README.md) with an additional budget of 200 FEMM 5 executions, including verification. No policy training or Experiment 6 data are involved. The original 75-move controller, 180-cell allotment, materials and group 5 armature force on the half model are unchanged.

## Budget and order

1. **1–6**. Solve the 73.73560229915084 N predecessor and 73.79336957338529 N incumbent at each of three mesh settings. Start at 0.5 mm and reduce the specified block size to 0.1 and 0.06 mm. The original solver already creates many small elements at 0.5 mm. Check actual mesh sizes and air-gap resolution in each solution. Change only the 576 explicitly sized blocks. Leave the coils, external region and SmartMesh settings as supplied.
2. **7–100 and 101–194**. Solve two frozen lists of 94 designs on the original mesh. The first group moves a cell with four occupied face neighbors, the second moves a boundary cell. The order is for accounting. Parallel completion order is immaterial. Neither list can change after viewing measurements. Keep all results even if the initial mesh sensitivity test fails.
3. **195–200**. Re-solve the incumbent and the most promising new challenger by measured original-mesh force at all three settings in independent sessions. A tie goes to the earlier numbered proposal. If the incumbent still wins, this last comparison tests its lead over the best challenger. The checks cannot supply another candidate. No failed solve will be silently replaced.

## Selection

Enumerate all 180 × 108 one-cell relocations from the incumbent. Require a valid action sequence from reset. Reject the original study's paid layouts and the historical exclusion list across available excitations. The enumeration audit found 522 feasible layouts, including 84 previously charged, five other historical masks, 249 new interior and 184 new boundary designs. Interior removals can leave a hole. There is no manufacturing constraint on holes in this benchmark.

Use the frozen three-member force predictor from the imagination experiment. For each group separately, compute a weighted average of two percentile ranks, with 80% on higher predicted force and 20% on lower magnetic flux density at the removed cell in the incumbent. Use the archived cell-center field magnitude, stored at half precision and clipped to 2 T. Best rank scores 1 and worst 0 before tie averaging. Break ties by higher prediction, then ascending mask. Low field is a heuristic for identifying expendable material. The weights are design choices. This study cannot isolate their effect.

## Decision

Retain the incumbent unless a candidate exceeds it by more than 0.00001 N at the original mesh and repeats within 0.001 N with the same ordering. Assess each comparison separately for mesh sensitivity. Require matching meshes within each pair, strictly increasing triangle counts overall and in the 1 mm gap, the same force ordering on all three levels and a change of less than 0.01 N in the paired difference between the two finer levels. This is a numerical stability screen on this model. It does not establish continuum convergence or validate real hardware. Report the original-mesh result even if the screen fails. The aspirational target is 74 N on the original setup.
