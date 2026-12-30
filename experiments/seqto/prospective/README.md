# Can five final checks beat ordinary PPO?

**Keep ordinary PPO for this C-core.** The geometry correction made better choices than the old surrogate. At a fixed cost of 200 FEMM evaluations, its best verified design was still 0.145% weaker than PPO on average. It missed eight designs PPO had already reached. Even perfect selection from these candidate pools could have gained only 0.049% on average.

The [protocol](protocol.md) was committed before new solves. All 27 paired runs reached the full budget. They combine three selected PPO policies, three excitation levels (375, 500 and 625 ampere-turns) and three fresh random streams. They share one environment and often revisit the same geometry. Treat these as paired diagnostics within one device.

## The 200-call result

The endpoint is the highest FEMM force among paid layouts, including intermediate states. Gains are means of paired percentage changes in force. Wins, ties and losses count streams, with a tie tolerance of 0.00001 N.

| Strategy compared with ordinary PPO | Wins | Ties | Losses | Mean gain |
|---|---:|---:|---:|---:|
| First five full layouts | 0 | 7 | 20 | −0.532% |
| Original surrogate | 0 | 11 | 16 | −0.361% |
| Correction without spatial inputs | 1 | 10 | 16 | −0.389% |
| Geometry correction | 3 | 16 | 8 | −0.145% |
| Perfect hindsight, diagnostic only | 3 | 24 | 0 | +0.049% |

Compared directly with the original predictor, geometry won 10 times, tied 17 times and never lost. The average gain was 0.217%. Against PPO it lost on average for each designer (s0 −0.211%, s1 −0.108%, s2 −0.117%). It tied the original predictor on every s2 run. The predeclared screen required a positive mean against both comparators for every designer. **The correction failed that screen.**

[All paired scores](results/runs.csv) · [Comparisons](results/summary.csv) · [By designer](results/designers.csv) · [By case](results/cases.csv)

## Why the old shortlist result looked better

The [earlier test](../results/calibration/README.md) asked whether five shortlisted designs from an already solved pool included a near-optimal one. In operation, PPO needs a solved field for each new intermediate layout to choose its next move. The shortlist cannot recover that cost. At 180 iron cells, legal actions cannot add more iron. That is the point at which a solve can be deferred without changing subsequent geometries.

Each arm paid once per distinct layout including reset, even for cached fields. Ordinary PPO paid in visit order. The other arms used the same stream, paid for 195 intermediate layouts and reserved five calls for full designs. Across the 27 runs this exposed just 81 extra full candidates, three on average. Only three runs offered any improvement over PPO. The geometry correction found the winning design in all three. In the other 24 runs, the best possible outcome was a tie. Its eight losses more than offset its three wins.

For example, designer s0 at 500 AT on the first stream reached one extra full candidate. Selecting it improved force by 0.798%. Conversely, at 625 AT for s0, all three corrected shortlists missed PPO's best result. The best available design had not improved. Checking every candidate after the choices were fixed lets us distinguish missed opportunities from the limits of the search.

The geometry shortlist came within 1% of the best full candidate in 22 of 27 runs. Including paid intermediate layouts raised that to 26 of 27 against the entire pool. Neither success rate answers whether the method beats ordinary PPO. A separate [replay of the old archive](results/archive.csv) found zero opportunities in nine cases at this budget.

[Opportunities per stream](results/opportunities.csv) · [Coverage](results/coverage.csv) · [Secondary analyses](secondary.md)

## Would changing the budget help?

These are separate experiments on nested prefixes. A shortlist picked at 100 calls can differ from the one picked at 200.

| Charged calls | Geometry vs PPO | Wins / ties / losses | Hindsight upper bound vs PPO |
|---:|---:|---:|---:|
| 100 | −0.024% | 0 / 25 / 2 | 0.000% |
| 150 | −0.055% | 4 / 17 / 6 | +0.144% |
| 200 | −0.145% | 3 / 16 / 8 | +0.049% |

## Rebuilt force predictor

We separately evaluated the new three-member ensemble on its held-out designer, s2. This follow-up used the same candidate lists, with no additional solves. On 178 distinct full layout and excitation pairs, median absolute percentage error fell from 10.90% to 1.51%. On the 163 pairs with no exact mask match in any eligible training source, it fell from 11.47% to 1.72%. The rebuild changed both training data and field decoding, so the improvement cannot be assigned to either factor in isolation.

At 200 calls the rebuilt model tied PPO eight times and lost once, averaging −0.031%. Even perfect selection could only tie PPO in all nine s2 runs. This supports the model's value for force estimation. Its value for search needs a different test.

[Rebuilt model scores](results/rebuilt.csv) · [Force errors](results/rebuilt_errors.csv)

## Validation and limitations

- All nine independent, uncached greedy re-solves reproduced the archived force within 0.000004 N. Each generated greedy layout and action prefix matched its reference. All 3,315 plays, including partial plays, were reconstructed from the actions to audit request order.
- The trial ran 1,571 new native FEMM 5 solves. Of these, 1,333 were for generation, 213 for verification and 25 only for the hindsight diagnostic. Nine uncached validation solves and two preliminary solver checks were separate. Logical budgets charge cache hits and are independent of the physical work shared across arms.
- Fresh sampling can revisit old designs. Of 661 full candidate occurrences across 27 pools, 377 had appeared in the corresponding original PPO archive. Three candidate occurrences matched a correction training mask at some excitation. As a sensitivity check, dropping the three affected streams left 3 wins, 14 ties and 7 losses against PPO (−0.145%).
- The hindsight bound applies to these candidate pools and budgets. It does not bound the performance of different search policies. The next useful experiment should change which layouts get generated. One possibility is to use the rebuilt model to propose previously unseen completions from a partially filled design, then spend a fixed part of the same budget verifying them. Preserve the best paid incumbent and measure how often the proposed completions actually improve it.

[Solver accounting](results/accounting.csv) · [Greedy controls](results/validation.csv) · [Reproduction instructions](reproduction.md)

Run `python -I -S report.py` here for the standard-library check. The full solver run requires the private data and software listed in the reproduction instructions.
