# Does geometric diversity improve force at 625 AT?

Frozen on 20 December 2026 before new solver runs. The earlier s2 streams selected the same five masks four times at 625 ampere-turns. Those five had 178 of their 180 iron cells in common. This experiment changes only the last selection rule and tests whether the verified force improves under the same 200-request budget.

## Inputs and cases

Use the same [physical problem and force convention](../completions/method.md), [solver and model inputs](../completions/kit_files.json), [PPO generator](../prospective/generate.py), [completion search](../completions/plan.py) and [configuration](../completions/protocol.md) as revision `8221ff01fcc23719ff3ee8c94955fdf2cb03c920`. Freeze the original s2 policy, three-member predictor, 180-cell cap, 75-step horizon, excitation of 625 AT, 241,835 historical geometry exclusions and two-wave candidate generation. No fitting, recalibration, changes to branches of the search, or filtering by results. The previous solver cache can supply answers but cannot change a ranking or the charge.

- Primary evaluation uses eight new s2 streams numbered 20261224 through 20261231 inclusive. These are independent random inputs to the same policy on one device. Repeated layouts are possible.
- Separately replay the four earlier s2 streams 20261220 through 20261223. Keep their proposals and direct and random choices fixed. They motivated this experiment. They cannot contribute a primary win.
- Each arm pays for the same first 195 distinct PPO requests including reset, intermediate and full layouts. Keep the best paid force. PPO takes its next five distinct requests in order. Each alternative verifies five previously unpaid full layouts. Charge repeat hits across arms and streams separately. A single physical solver result may serve multiple arms. No arm may inspect uncharged labels. Incomplete cases or fewer than five available full proposals invalidate the complete screen. Do not replace a stream.

## Selection rule

Use the same pool and deterministic sorting as the earlier direct ranking. Sort by decreasing predicted force, breaking ties by ascending mask key. Direct takes the first five. Random draws five without replacement from the sorted keys using NumPy default_rng([2, 625, stream, 51]) as before.

The diverse shortlist keeps the first-ranked prediction. For each of the four remaining positions take the highest-ranked available mask at least **12 bit positions** away from **every** earlier pick. Distance is the population count of the XOR of the two packed masks. Both have 180 cells and zero padding, so a distance of 12 moves six cells. This target is three times the largest pairwise difference observed in the old repeated shortlist. It is a fixed heuristic. If the pool has no qualifying mask, lower the threshold by two at a time to a minimum of two. Restart at 12 for each slot. Record the threshold, score rank and achieved minimum distance. Never tune this on measured forces.

Lock all proposals and selections before requesting new completion labels. A fresh PPO rollout may already have rendered intermediate layouts beyond the cutoff. The planner receives only the paid prefix, the fixed exclusions and the model. A separate audit replays legal actions. Do not exclude coincidences with PPO's last five or other streams. Compare to the old result only after locking.

## Decision and diagnostics

Primary endpoint is the highest paid force in newtons after 200 calls. Compare diversity against direct and against PPO, paired within each stream. Report mean and median of 100 times (diverse / comparator − 1), all differences, and wins, ties and losses with 0.00001 N tie tolerance. Report random as a control for final selection. Advance to broader testing only with a positive mean and more wins than losses against **both** direct and PPO in the eight fresh cases. A higher force than the previous four-run best of 73.73560229915084 N is a separate descriptive result. A new PPO record alone is not evidence for diversity.

Separately compare each last-five maximum before retaining the prefix, distinct masks within and across streams, distances, frequencies of relaxation and overlap with the earlier five. Determine whether any gain comes from a new selection. Re-solve the unique final winners of PPO, direct and diversity, and the strongest distinct direct and diverse proposals per stream, in empty caches. Require agreement to 0.001 N. These checks are validation only and cannot affect selection. Report physical executions separately from logical charges. This is an exploratory test of one selection rule on one device.
