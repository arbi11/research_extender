# Experiment 12 · Local field guidance at 625 AT

**The record stays at 73.79337 N.** The strongest new layout reached **73.52736 N**, a loss of 0.26601 N (0.36%). It moved two iron cells and came from a prespecified combination of previous edits. None of the 196 new layouts reached 74 N. Repeating the incumbent and the three leading challengers reproduced their forces exactly.

[Search protocol and initial selection](https://github.com/arbi11/research_extender/commit/2b4a72362d702f1252a64a3a76c2d292177f212b) · [All measurements](results/calls.csv) · [Summary](results/report.json) · [Offline replication](reproduction.md)

## The search

All 200 fresh FEMM analyses used the 625 AT half model, the original mesh, group 5 force integral, 180 iron cells and legal controller paths of at most 75 moves. The starting field was already available. Four waves used 49 fresh layouts each. After wave one, we used the global leader and the strongest different layout in the previous wave. The frozen Experiment 11 model used 3 × 3 patches of iron and squared field in the solved parent. For two to four relocations, we summed contributions at the same field. The adjusted variant also used historical forces plus results from completed waves. The exact quotas and candidate restrictions are in the [protocol](protocol.md).

| Wave | Starting calls | Best call | Force (N) | Difference from record (N) |
| --- | --- | ---: | ---: | ---: |
| 1 | Incumbent | 3 | 73.52736 | −0.26601 |
| 2 | Incumbent and 3 | 64 | 73.36034 | −0.43303 |
| 3 | Incumbent and 64 | 140 | 73.51919 | −0.27418 |
| 4 | Incumbent and 140 | 185 | 73.25557 | −0.53780 |

Only two designs improved on their immediate parent. Both began at call 64. Call 127 gained 0.14119 N and call 140 gained 0.15886 N. The global leader never changed. Calls 197–200 verified the incumbent, 3, 2 and 140 respectively.

| Selection method | Designs | Best force (N) | Median change from parent (N) |
| --- | ---: | ---: | ---: |
| Frozen model | 96 | 73.50153 | −2.35816 |
| Adjusted model | 96 | 73.51919 | −0.89497 |
| Prespecified combinations | 4 | 73.52736 | −0.53628 |

These groups drew from an overlapping pool in a fixed order. They had different quotas. Comparing group maxima cannot establish that one method would outperform another in independent searches. Multi-cell generation covers a subset of legal edits. The result leaves both local and global optimality open.

## Why the most promising one-cell predictions failed

The initial screen found 245 certified, previously unmeasured single moves after historical exclusions. Eight scored above zero. FEMM rejected **all eight**. The average prediction was +0.215 N and the average observation was −2.147 N. The strongest prediction, call 5, was +0.559 N. The measured change was −2.138 N. Across every wave, 23 selected one-cell edits had positive frozen scores. All 23 lost force relative to the design that generated them.

The three donor locations in those initial eight predictions were each occupied in 522 of 523 training designs. Each donor appeared in eight training deletions, but all eight led to **the same single training layout for that donor**. Counting those edges overstates how many different layouts show what happens when that cell is missing.

For call 5 the location term contributed +1.951 N, iron context +1.700 N and field context −3.092 N. Those are fitted terms, without a causal interpretation. Removing the three rare layouts and refitting reversed all eight signs and gave an average prediction of −1.931 N. This check was designed after observing the failures. [Training support and score decomposition](results/support.csv)

## Would a stability check help?

We [specified an exploratory test](https://github.com/arbi11/research_extender/commit/711bb8a06ee00a93d98a44a03904fc872b57e8c7) after diagnosing the initial failures. Remove one training layout and all its incident edges, refit from scratch, and repeat for all 523 layouts. Reject a positive recommendation if any refit makes it nonpositive. When rejected, keep the starting design. No alternative edit is substituted.

The rule flagged all 23 failed positive one-cell predictions selected in Experiment 12, including the original eight. These are selected observations. The rule was developed using this run and has yet to face a new search. It supplied no additional measured force and saved no calls in this experiment.

| Archived decisions | Starts | Useful moves blocked | Harmful moves blocked | Original gain (N) | With check (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 625 AT | 88 | 3 | 3 | 0.51141 | 0.51178 |
| 500 AT | 110 | 2 | 2 | 0.32054 | 0.32708 |
| 375 AT | 79 | 0 | 3 | 0.26589 | 0.26844 |

The rule would have changed 13 of 277 earlier decisions. The change in average gain was small at every excitation. The 625 AT difference was just +0.00037 N. The next prospective test should use new starts and compare stable and original choices on the same menus, with the option to stay. Measure missed improvements, harmful moves and the cost of obtaining the initial field. A rule that declines every move cannot by itself raise peak force.

[Decision replay](results/refits.csv) · [Summary](results/stability.csv) · [Computation](stability12.py)

## What was verified

Every selected action path, exclusion, budget entry, FEMM model and solution hash was checked. All 200 answers had the same 56,457 node positions and 112,092 triangles. Reopening the saved solutions using the same FEMM postprocessor reproduced all 200 force values and 126,000 quantized center readings exactly, without re-solving. See [readback results](results/readback.json). This establishes same-mesh repeatability. It does not establish mesh convergence, agreement with another solver or physical accuracy. This experiment tested a signed local field model. It provides no direct comparison of JEPA or Riemannian metrics.
