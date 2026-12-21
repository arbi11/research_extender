# Experiment 10 · Does the 1 T cutoff transfer at 625 AT?

Fixed 21 December 2026 before the first new solve. [Experiment 9](../exp9/README.md) suggested the cutoff after measurement. This is a new test on related designs.

## Sampling and intervention

Use the [previous frame and sample](../exp9/lock.json). Remove all 100 measured pairs from 2,452. The remaining counts for A through E are 582, 0, 904, 385 and 481. To increase the chance of observing high fields without inspecting the new labels, sample 10 A, 10 C, 40 D and 40 E without replacement. D and E contained all previous high-field observations. Group B has no remaining case. Within each family sort by the before key and use CPython 3.12 Random(2026122110). Shuffle pairs and assign 50 before-first and 50 after-first call IDs. Recheck legal paths and the prior exclusion history. Publish both hashes before measurement. No substitutions or optional stopping. This sample intentionally overrepresents D and E.

Keep 179 iron cells fixed and move the remaining one from (14, 8) to (8, 23), zero-based. Reuse the FEMM 5 half model, nominal 0.5 mm mesh, 625 AT and negative integral 19 for armature group 5. Use 200 distinct new solves in fresh sessions, one per endpoint, no repeats or retries. Record charges before analysis. Check model identity and actual mesh equality. Use after minus before in N and the same ±0.00001 N tie band as Experiment 9.

## Decisions before observing results

Use the pre-move field magnitude sampled at the donor center, as recorded on the existing half-precision normalized grid. Apply the move only below 1.0 T. Equality means stay. No tuning. Verify both sides even if the rule would abstain. This evaluates decisions with a known starting field. It saves no solves in this validation run.

The primary practical outcome is mean force under the rule minus always moving across all 100 starting layouts. Skipping an unfavorable move adds its avoided loss. Skipping a favorable move costs its gain. Also report gain over staying, win and loss counts, conditional means and medians, subgroup sizes and the largest changes. Compare the strongest endpoint with 73.79336957338529 N, descriptively.

Test whether the low-field win rate exceeds the high-field rate within families using the exact one-sided conditional test in stats10.py at 0.05. Condition on the two field group sizes and total wins per family. Count ties as non-wins. Only families containing both categories contribute. Weight their win-rate differences by low count times high count divided by family size. This tests association under exchangeability within families. Similar designs may share finer structure. It does not test the mean payoff, establish causation or identify an optimal cutoff.

Report results for the deliberately enriched sample. Do not pool with Experiment 9 or extrapolate to unrelated designs, meshes or excitations.
