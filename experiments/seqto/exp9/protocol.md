# Experiment 9 · Paired test of the 625 AT iron relocation

Frozen on 20 December 2026 before measuring either side of the new pairs. Experiment 8 found five favorable pairs after seeing its results. Those pairs and all other known measurements are excluded from this test.

## Question and outcomes

Move one iron cell from (14, 8) to (8, 23), using zero-based row and column. Keep all other sites fixed, total iron at 180 cells and excitation at 625 AT. Use the original FEMM 5 half model, nominal block size 0.5 mm, armature group 5 and negative integral 19. The signed difference in newtons equals the after reading minus the before reading.

Count every improvement larger than 0.00001 N, every loss below −0.00001 N and all ties between them. The primary outcome is wins out of all 100 pairs. A tie or loss refutes consistent strict improvement on the sample. Report the smallest, median, mean and largest differences plus counts above 0.01 N and 0.1 N. These supplementary thresholds indicate magnitude. They are not estimates of solver uncertainty. The original-mesh record of 73.79336957338529 N and 74 N are secondary comparisons only. No repeat budget is available to confirm a potential record.

## Eligible population and sample

Use the two [Experiment 8](../exp8/README.md) local pools. For each mask with exactly one tested site occupied, construct both orientations, merge duplicates and discard any pair with either side in the history of 243,985 layouts. This includes the 195 distinct Experiment 8 charges. Require a legal construction from reset for both sides using the original 75-move controller. The path generator is constructive, so omitted cases may still be legal. This defines 2,452 eligible pairs in these pools.

Assign each pair to the nearest of the original five Experiment 8 starts by occupancy differences outside the two tested sites. Earlier group wins ties. For A, B, C, D and E the counts are 607, 1, 942, 401 and 501. Draw 25, 1, 38, 16 and 20 respectively, close to proportional allocation with coverage of every family. Use Python 3.12 Random(2026122009), sample without replacement in each sorted stratum, then shuffle the 100 pairs. Shuffle an equal split of before-first and after-first assignments for scheduling. Actual parallel completion order does not change the analysis. The sample uses geometry and legal paths only. No force estimates guide the selection.

## Execution and interpretation

Lock the population and all 200 choices before measurement. Spend exactly one new FEMM execution per distinct mask with a fresh session and no cache. A failed charged call stops the run for inspection. No replacements, additional solves or optional stopping. Check action paths, model files, coil current, and mesh matching.

Report the unweighted 100-pair result. Also estimate the eligible-pool win rate and mean change by weighting family results by their population shares. Use a conservative 95% design-based interval for the eligible-pool win fraction by combining simultaneous two-sided exact hypergeometric intervals across the four sampled families, with Bonferroni adjustment. Family B is fully observed. This quantifies sampling uncertainty conditional on this finite population.

Describe results by family and by pre-move iron occupancy around each site. Count eight surrounding positions at the source and the four edge-sharing positions at the destination. The group comparisons are descriptive. This run concerns related C-core designs on one mesh and excitation. It cannot establish an always-beneficial rule across other designs or devices.
