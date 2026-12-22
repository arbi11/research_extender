# Apply the completion experiment to a different problem

Use this template when a deterministic, expensive evaluation returns one score to maximize and you can generate legal completions without querying that evaluator. The [C-core study](../README.md) has its own solver, geometry and model. To reproduce its numbers, follow [the original procedure](../reproduction.md).

## Run a complete example

From this directory with CPython 3.12, run these two commands. Both work offline with the standard library.

```bash
python -S example.py
python -S test_paired.py -v
```

[example.py](example.py) assigns nine jobs to machines A and B. Each character adds a job to the indicated machine. The empty assignment is the reset. The baseline traverses the assignment tree in depth-first order. The score rewards assigned work and subtracts the slower machine's total time. For full assignments, maximizing this score minimizes completion time. The estimator ignores setup time. The evaluator charges one extra time unit per job on A and two on B.

The five tests should pass. The example produces the following scores on CPython 3.12. Random selection wins this synthetic case. One case demonstrates how to test the method, and offers no evidence about performance on your problem.

| Method | Distinct charged states | Best score |
|---|---:|---:|
| Baseline | 200 | 154 |
| Direct prediction | 200 | 159 |
| Parent correction | 200 | 159 |
| Random selection | 200 | 161 |

## Replace the functions in the example

[paired.py](paired.py) supplies the accounting and comparisons. A history is an ordered tuple of pairs `(key, measured_score)`. Each key is a canonical string identifying everything that changes a solver result, including operating conditions. If multiple paths have the same physical key, charge once and retain the first visit's action context for replay.

| Function or input | Adapter contract |
|---|---|
| `next_new(history)` | Return the next distinct baseline key. Internally replay repeat visits from paid answers. Include reset and intermediate states. During evaluation, the baseline sees only its own measurements. |
| `solve(key)` | Return a finite measured score. For minimization, negate the cost in both solve and predict. A cache hit costs one evaluation in each arm that requests it. |
| `generate(prefix)` | Yield pairs of a paid parent key and a nonempty sequence of string action tokens. Use only paid observations, legal transitions, frozen predictions and pre-trial data. Use deterministic ordering. |
| `replay(parent, actions)` | Reapply actions under the original constraints. Reject illegal, overlong or incomplete paths by raising an error. Return the canonical final key. |
| `predict(key)` | Return a frozen estimate on the same scale for both parents and children. Never call the expensive evaluator here. |
| `excluded` | Supply canonical keys fixed before the trial, including relevant training exposures. For exposure across multiple operating conditions, filter the underlying design identities inside generate as well. Do not inspect the baseline's remaining requests. |

## Run a paired study

1. Fix the baseline, estimator, input versions, held-out cases, seeds, budget, final verification count, scoring rule and decision threshold. Split by independent unit before fitting. Define what happens if a baseline stops early or a pool has too few candidates. The template raises errors on shortfalls.
2. Use `extend((), budget - k, next_new, solve)` to collect the prefix. The defaults in `freeze` are 200 total requests and five final checks. Set them explicitly for a different budget.
3. Call `freeze` as in the example. For duplicate completions the first legal path supplies the parent. Direct ranking uses the predicted score. Local ranking uses measured parent plus predicted child minus predicted parent. Ties sort by key. The random arm draws without replacement from the same pool. It controls for final ranking only.
4. Archive each `plan.snapshot()` and `plan.digest()` privately before evaluating any remaining states. Preserve the case ID, seed, model version, exclusions and solver settings separately. The digest detects changes relative to a saved snapshot. The callbacks are trusted code. For strict separation, give the planner only the paid prefix and frozen inputs in a separate process.
5. Run `evaluate` with the saved digest. Keep the full returned histories. Each arm retains the best measured prefix result. Shared keys can reuse measurements while each arm pays for its own choices. Record actual solver executions and model runtime separately.
6. Compare `best_value` per pair, recording wins, ties and losses. Use absolute differences for objectives with zero or negative values. Retain losses and report fresh cases separately. Check how often shortlists repeat across seeds before interpreting a gain.

The C-core study used a 75-step horizon, 180 iron cells, two search waves and a NumPy sampler. The example uses exhaustive suffix enumeration and Python's random sampler. Port your own action limits, search bounds and data splits. For noisy outcomes, variable solver costs, or final-only objectives, redefine replication, accounting or eligible incumbents before using this template.

## Moving to another electromagnetic design

For a motor, see the [worked mapping and blank study record](new_study.md). It shows why a single torque score can cost several field solves and how to count them. Keep the original C-core results as a reference for the software checks only.
