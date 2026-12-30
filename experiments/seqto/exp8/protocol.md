# Experiment 8 · Five starting geometries at 625 AT

20 December 2026. Continuation of [Experiment 7](../exp7/README.md). The target is **above 74 N**, and the prior record on the original mesh is **73.79336957338529 N**. Freeze all rules before generating new solver labels. Selection rules are engineering choices based on experience with this device and on inspecting preliminary prediction-only diversity. This is one record attempt.

## Generate and separate starting designs

Run 10,000 imagined trajectories under the frozen three-member field and force predictor and the original SeqTO-v3 controller. Use 3,000 plays from s0, 3,000 from s1 and 4,000 from s2. Play zero of each policy is greedy. Subsequent noise comes from the NumPy seed tuple (policy number, 625, play number, 8). Maximum 75 legal moves. Terminate at 180 iron cells or exhaustion. Track all paths, including duplicate endpoints.

Deduplicate full 180-cell endpoints, keeping the first action trace in policy and play order. Exclude the prior archive, previous refinement charges and Experiment 7 proposals that received ground truth, giving 243,790 distinct blocked masks. Apply the same exclusion to both refinement waves. The five seeds are taken greedily by highest predicted force, requiring at least **eight relocations** from every seed already selected. One relocation toggles two positions. Reduce the separation by one and restart the selection only if five cannot be found. Report the actual distances including distance from the incumbent. This quantifies geometry, without asserting topological inequivalence.

## Allocate 40 independent FEMM executions per group

- Measure the selected start once. Groups A through E use calls 1–5.
- Measure 19 legal refinements per start in wave one, calls 6–100. Within each group recenter on the strongest measurement so far.
- Measure 19 more refinements per group in wave two, calls 101–195. Earlier calls win exact ties. No repeated layout across the first 195 calls.
- Confirm each group's strongest candidate once from a fresh session, calls 196–200. Include the starting design in the comparison. No unused calls or allocations move between groups.

Use matched original-mesh FEMM 5 settings with 625 AT, 180 cells, integral 19 on armature group 5, half-domain force in newtons. Require agreement within 0.001 N on each repeat. Credit a new record only if the original reading and repeat both exceed the incumbent by more than 0.00001 N. For the 74 N target, require both above 74 N. Report the strongest new result separately from the retained benchmark. Do not use the incumbent as a free search seed or as a scored result of this experiment.

## Two waves of local search

Each wave explores moves of one to three iron cells. A multi-cell removal is a connected patch touching the boundary. Allow interior as well as boundary removal for a single cell. Additions come from unions of clipped brush footprints. Filter for construction paths from reset and replay all selected paths using the original controller.

Within each radius, screen a bounded pool across distinct addition patches. Favor low peak field magnitude in the removed cells, reserving a quarter of the screening order for deterministic sampling by mask hash. Attempt up to 320, 320 and 384 proposals for radii one, two and three. Use the parent field from the actual FEMM solve, clipped to 2 T at cell centers. Screened proposals need a complete legal witness to enter the model ranking.

Score within each group using 80% predicted force percentile plus 20% preference for lower peak donor field, with average ties. Break ties by higher predicted force then ascending mask. Take the top eight by combined score, then four by predicted force alone, then up to two further choices at each radius. Fill remaining slots by combined score. Limit a particular removed patch to two choices per wave unless needed to fill the budget. Skip already assigned masks in group order. Freeze each wave's entire shortlist before measurement. Log predicted and measured forces separately. The quotas, screening limits and field weights have no optimality guarantee.

A failure to set a record does not establish any optimum. A new leader on the original mesh would need a separate sensitivity test. These 200 solver calls exclude neural predictions, earlier training and prior experiments.
