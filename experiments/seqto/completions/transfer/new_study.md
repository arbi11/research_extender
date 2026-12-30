# Design a new paired experiment

This is a planning template. The only measured device in the [original experiment](../README.md) is the C-core actuator. The scheduling [example](example.py) is synthetic. The motor scenario below illustrates a possible port. No motor optimization was run.

## Example of a port to an interior permanent-magnet motor

Suppose the objective is higher mean torque without violating a ripple constraint. For a fixed drive point, evaluate the same rotor angles for every qualifying design. Let one **design evaluation** be an entire sweep, even if the design is already in the cache. If a complete sweep costs 12 field solves, a budget of 200 design evaluations is 2,400 field solves. A 195 + 5 split then means 2,340 for the shared history and 60 more per arm. These numbers are illustrative. A real study must select its angle grid, convergence criterion and budget before seeing the results.

| Decision | What to change |
|---|---|
| Physical key | Canonical rotor geometry, material and magnetization, drive point, angle grid, symmetry convention, mesh and solver version. Derive a separate geometry identity for the train/test split. |
| Baseline | Choose the existing design algorithm. Replay all feedback it consumes, including failed evaluations and the cost of intermediate steps. Ensure each strategy starts with identical information. |
| Proposals | Change legal parameters such as barrier positions, subject to magnet volume, web and bridge thickness, clearance and manufacturability constraints. Record the edit sequence and independently validate the final geometry. |
| Predictor | Fit or supply a torque estimator using training designs only. Check its ranking on held-out designs and support for any partial states used in local correction. The C-core checkpoints predict force in newtons and do not predict torque. |
| Eligibility | Define feasibility before optimizing. A partial rotor that cannot be manufactured cannot be the reported winner. Use a feasibility-aware endpoint if the maximum over the entire history is inappropriate. |
| Verification | Recompute the best designs using an empty cache. Keep mesh refinement and extra drive-point simulations in a separate validation ledger, outside selection. Report whether rankings survive. |

The [Python template](paired.py) assumes every request costs one unit, every score is eligible for comparison and repeated evaluations are deterministic. Under those assumptions, a fixed sweep can be one unit. If angles are solved adaptively, a failed mesh consumes variable resources, or only completed designs qualify, change the accounting and endpoint before use. Report both the charged budget and the actual compute consumed. Do not silently retry until a design succeeds.

A baseline with no meaningful partial designs can still be compared against proposed neighbors of previously paid complete designs. In that case define edits and feasibility for whole designs. If no practical baseline, cost definition or independent test set exists, describe the exercise as exploratory.

## Copy this record before starting a study

Keep the record in a new study directory. Record each decision in the first table, commit the protocol and store sensitive details in a private manifest identified by checksum. Fill observed outcomes only after choices are frozen.

| Freeze before evaluation | Decision to record |
|---|---|
| Study identity | Question, date, code revision, model and input checksums, evaluator and environment versions |
| Physical target | Measurement, units, direction, operating points, constraints, feasible incumbent rule |
| Split | Independent test unit, training exposures, related-geometry exclusions, development and fresh cases |
| Comparison | Baseline and policy checkpoint, candidate generator limits, predictor, final selection rule and controls |
| Cost | Cost unit, total budget, reserve, reset and intermediate charges, cache accounting, failed-solve rule |
| Randomness | Seeds, random generator and sampling order, tie-breaking rule and tolerance |
| Decision | Primary contrast, aggregation, minimum meaningful effect, advancement rule and criteria for inconclusive runs |
| Audit | Locked plan hashes, independent legality check, checks for leakage, confirmation and convergence procedure |

| Archive after evaluation | Evidence to retain |
|---|---|
| Per case and arm | Ordered requests, shared history, incumbent, selected IDs, estimates, true scores, eligibility and final choice |
| Cost | Logical charges, actual physical solves, failures, cache hits, planning time and environment metadata |
| Results | Paired differences including ties and losses, distribution by operating point, repeated winners and shortlist diversity |
| Interpretation | Prespecified decision, separate post-hoc findings, deviations, remaining uncertainties and next experiment |
| Reproduction | Pinned source and entry point, private input inventory and hashes, independently rerun outputs and any discrepancies |

## What to test first when changing the shortlist

The original 625 AT runs repeatedly chose five near-identical proposals. One follow-up could always keep the top prediction, then use a minimum geometric distance between selections. For that study, specify distance, thresholds, tie handling and a fallback for too few candidates in advance. Compare against the unchanged direct strategy, random selection from the same pool and the baseline on fresh streams. Report whether diversity increased and whether the best verified score improved. Those are different questions.
