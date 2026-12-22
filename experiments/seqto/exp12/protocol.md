# Experiment 12 · Can source-field guidance beat 73.79337 N?

Freeze the policy, search code and [first selection fingerprint](first.json) before new measurements. Use the original 625 AT C-core half model, 180 iron cells, SeqTO-v3 actions and at most 75 moves. Report the best new FEMM force minus 73.79336957338529 N. A win requires a gain above 0.00001 N, successful repeat and consistent baseline. Flag reaching 74 N separately. Same-mesh numerical repeatability alone cannot establish discretization accuracy.

## Budget

Use exactly four waves of 49 distinct new designs. Charge each analysis in a fresh FEMM session before launching it. An incomplete paid call stops the experiment. No retry. Reserve call 197 for the archived incumbent and 198–200 for the three strongest new designs, in descending order with earlier call breaking ties. Keep every outcome. Measure the negative of group 5 block integral 19 with the original nominal 0.5 mm sizing. Record 630 center magnitudes at each solved design.

## Selection

Exclude 244,385 historical keys through Experiment 10 plus every already selected mask. Experiment 11 used archived data. Start from the archived field. For waves 2–4 take the current global leader including the incumbent and the best different design in the last wave. Use each parent's own measured field. Write the whole shortlist and input fingerprints before measuring each wave.

Generate unions of clipped brush additions. Allow every single-cell deletion, contiguous boundary cuts of sizes 2–4, combinations among the 14 lowest-field removable cells and donor sets from the joint fixtures. Require brush coverage and certify each chosen endpoint by replaying an explicit path from reset. Multi-cell proposals are a restricted neighborhood. Drop uncertified endpoints. Break score ties at nine decimal places by mask key.

- **Frozen** uses the Experiment 11 signed ridge model with current iron, squared field patches and occupancy change. For several relocations sum the contributions at the same parent. This extrapolates beyond one-cell training. Select even if scores are negative so the search can explore.
- **Adjusted** uses the same model plus a new parent-specific ridge correction. For each of the 383 full-volume historical measurements from local refinement and Experiment 7, and each completed search call, regress measured minus frozen change on the binary changed-cell vector. Use no intercept, unit ridge penalty, inverse squared relocation count weights capped at one. Subtract 0.20 N per changed cell divided by the square root of one plus weighted support. This penalizes unsupported extrapolation.
- **Joint** combines promising edits from past measurements in four prespecified layouts. See hedge() in [the generator](search12.py).

| Parent | Joint | Frozen by size 1 / 2 / 3 / 4 | Adjusted by size 1 / 2 / 3 / 4 |
| --- | ---: | --- | --- |
| First wave | 4 | 12 / 6 / 4 / 2 | 3 / 8 / 6 / 4 |
| Global, each later wave | 0 | 6 / 3 / 2 / 1 | 2 / 5 / 4 / 2 |
| Recent, each later wave | 0 | 6 / 3 / 2 / 1 | 2 / 5 / 3 / 2 |

Select in table order within a wave. Skip duplicates. Backfill an exhausted size class in order 2, 3, 1, 4 using the same scoring rule. Compare predicted and realized directions against each parent, including the eight positive single-cell predictions from the incumbent. Quotas, sequential selection, conditioning on prior observations and reuse of the incumbent make comparisons descriptive. This is one adaptive peak-force search. It cannot identify superiority over an equally budgeted alternative optimizer or a global optimum.
