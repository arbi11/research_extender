# Experiment 13 · Does the uncertainty check help at 625 AT?

**The stability check reduced losses from 25 to 8 across 80 new starts. Its mean advantage was only +0.0142 N per start.** Six improvements were rejected, four of them large. The strongest new design in the separate search reached 73.56970 N. The record remains 73.79337 N.

[Protocol frozen before measurement](https://github.com/arbi11/research_extender/commit/ebde4ae4cd1c5a4ad7991561f487bc4ca4644f9f) · [All 80 comparisons](results/paired.csv) · [200 calls](results/calls.csv) · [Summary](results/report.json) · [Replication](reproduction.md)

## What we tested

Experiment 12 suggested rejecting any positive one-cell recommendation whose predicted gain changed sign when a single training layout was dropped. We tested this rule prospectively without changing the original Experiment 11 weights. For each new layout we measured the starting field. The model used the 3 × 3 iron and squared-field patches at the donor and recipient plus the occupancy change. Each of the 523 refits omitted one training mask and all incident edges. A nonpositive result in any refit meant staying with the original layout. This measures sensitivity to the training set. It supplies no calibrated probability of success.

We locked the top choices before obtaining any child force. Every recommended move was measured, including those the check rejected. Both policies saw the same legal choices at a given start. The 80 starts and 80 recommendations were all distinct and fresh. A stay has zero gain. The original model recommended moving in every case.

| Starting layouts | Number | Original gain | Checked gain | Difference |
| --- | ---: | ---: | ---: | ---: |
| Two or three relocations from the record | 40 | +3.8031 N | +3.5453 N | −0.2578 N |
| Five earlier families, new layouts | 40 | +1.1746 N | +1.4609 N | +0.2862 N |
| All starts | 80 | +2.4889 N | +2.5031 N | **+0.0142 N** |

These are one-step gains over each starting force. The average starting force was 65.67276 N. A nearby geometry can have much weaker force. The gains cannot be added to the record. No start was stronger than 73.05204 N.

| Outcome relative to staying | Original | Checked |
| --- | ---: | ---: |
| Improved | 55 | 49 |
| Lost force | 25 | 8 |
| Kept the starting layout | 0 | 23 |

The 17 avoided losses totaled 22.9423 N across cases. Six missed improvements totaled 21.8057 N. The median paired difference was zero. Among 57 accepted moves, 49 improved and eight lost force. The highest final choice with the check was the unchanged starting design at call 18. The strongest original recommendation reached 72.79478 N.

Removing the most influential start, call 11, raises the mean advantage to +0.09168 N. Across all 80 single omissions the range was −0.03865 to +0.09168 N. Nine omissions made the difference negative. The sample deliberately balances two types of starting geometry and contains related layouts. The small mean advantage is sensitive to that mix. These results favor the check when avoiding losses is the priority. They do not establish higher expected force across other design spaces.

## What caused the large misses?

This section is exploratory. We inspected the shapes **after** seeing the results. All 23 rejections involved the same three donor positions identified in Experiment 12. For each position, only one of the 523 training layouts lacked iron there. Only one or two of the refits per rejected move reversed the sign.

The four largest missed gains, at starts 8, 9, 11 and 20, each filled the deeper cell of a two-cell notch. The gains were 4.7004, 4.5174, 6.1063 and 4.8448 N. Together they account for 20.1689 N, or 92.5% of missed force. Calls 11 and 18 removed the same donor cell, but filling a notch gained 6.1063 N in case 11 while filling an enclosed vacancy lost 2.2674 N in case 18. The starting layouts and recipient locations differ. This comparison cannot establish a causal effect of notch shape.

For a reproducible description, count a recipient patch when seven of its eight neighbors are iron and the one empty neighbor is immediately above or below in array order. All ten selected moves with that pattern improved. Four were rejected. The corresponding left or right pattern improved in five of nine cases. These groups were identified retrospectively. The older 625 AT decision cache contained no examples of the first orientation among its 338 directed single moves. The other excitations had only five combined, with four wins. These older cases include both directions of all available edges, a different selection process.

[Per-edit context](results/context.csv) · [Orientation counts](results/orientations.csv) · [Analysis](context13.py)

A useful next test is to lock the patch definition and compare matched notch repairs and isolated vacancies while holding the donor and other conditions as close as possible. Compare keeping the original, applying the stability check, and testing the best stable alternative when the first choice is rejected. Track both avoided losses and missed force. The present comparison tested only the first two policies.

## Separate peak-force search

We spent the remaining 36 discovery calls in two batches of 18. The regression used individual changed cells and pair interactions. Its uncertainty estimate guided conservative and exploratory choices. We also tried six prespecified paired relocations, including interior cuts previously missed by a boundary-only generator. All earlier recommendations, including vetoed ones, were available to the search. The campaign saved no actual calls by declining a move.

| Selection | Calls | Best force |
| --- | ---: | ---: |
| Specified joint edits | 6 | 73.56970 N |
| Conservative regression | 20 | 73.40925 N |
| Optimistic regression | 10 | 72.91376 N |

The best result came from **call 161**, a specified two-cell edit. It was 0.22367 N below the incumbent. These methods shared candidate pools and were chosen sequentially. Their maxima are descriptive. This is a test of local prediction stability and uncertainty-guided acquisition, with no direct comparison of JEPA encoders or intrinsic distances.

## Integrity and limitations

We used the original half model at 625 AT, 180 iron cells, at most 75 controller moves and the same FEMM mesh. The 196 discoveries were excluded from 244,581 historical keys. Calls 197–200 repeated the incumbent and calls 161, 164 and 180 exactly. Neither the 74 N target nor a new record was reached.

An independent coverage calculation screened 1,555,200 possible donor-recipient pairs. It matched counts for 43,045 fresh candidates satisfying brush coverage and reproduced all 80 top choices. Thirteen higher-ranked proposals lacked a constructed path. That does not prove impossibility. Native verification matched every model, mesh fingerprint and answer hash. Reopening the answers reproduced all 200 forces and 126,000 quantized center readings exactly using the same FEMM postprocessor. No finer-mesh validation or physical experiment is implied.

[Readback](results/readback.json) · [Independent menu verification](checkmenus13.py) · [Deterministic refit tests](test13.py)
