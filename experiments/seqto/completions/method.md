# What the C-core experiment measures

Start with a controller that asks a field solver for feedback while adding iron. After 195 distinct layouts, save the best measured force. The controller can spend five more evaluations on its own search. Alternatively, a cheap model can examine hundreds of legal completions of earlier partial designs and send five of them to the solver. Which strategy ends with the better *measured* layout at the same budget?

This is a test of search and final selection using frozen models. There is no model training in the comparison. The [separate JEPA study](../results/transition/README.md) concerns representations of single moves. This experiment cannot validate a JEPA implementation.

## Physical problem and measurement

These conventions are read from the pinned model and solver code. See [kit_files.json](kit_files.json) for the exact file hashes. Coordinates below are zero based.

| Quantity | Frozen value or rule | Source inside the kit |
|---|---|---|
| Problem | Planar DC magnetostatics in millimeters, 40 mm depth, precision 1e−8, 30° minimum angle, smart mesh enabled | `book/C5/ccore_seqto_dqn.fem` |
| Material | Cold rolled low carbon strip steel with the nonlinear B-H table in that same file | Base FEM file and `C5/seqTO_v2_env.py` |
| Window | 18 × 35 grid with 1 mm cells. Rows 0–14 and columns 5–25 are designable except rows 0–8 of columns 11–13. This leaves 288 sites. | `C5/seqTO_v2_env.py` |
| Excitation | 375, 500, 625 ampere-turns (AT). The solver sets the current in `icoil` to AT divided by (500 × 27) amperes. | `circuit_current` and `ccore_femm.py` |
| Objective | Load the solution, select armature group 5 and negate block integral 19 to make attraction positive. Maximize this force in newtons. | `C5/thesis_redo/ccore_femm.py` |
| Other observations | Six armature field samples give mean magnitude in mT. The flux plane stores cell-center field magnitude divided by 2 T, clipped to [0,1] and rounded through float16. | Solver wrapper and [generation](../prospective/generate.py) |

The field is sampled at (row + 0.5, column + 0.5) in solver coordinates. The plotted layouts show array rows vertically and columns horizontally. A mask is 630 row-major bits packed most-significant bit first, with two zero padding bits. A unique solver key also includes excitation. Cache files are scoped to this solver configuration. A new material, mesh, winding, field convention or operating point requires a new cache namespace.

## Policy path

The reset places a 3 × 3 iron block around (1,6) and records the previous move as hard. Actions 0–3 move right, left, up or down by one cell. Actions 4–7 follow the same order, moving three cells or one immediately after a soft move. A move paints a clipped 3 × 3 brush, except a soft move after a hard move paints only the head cell. A move can reposition the head without changing iron. Forbidden moves and moves exceeding 180 iron cells are masked. Each play lasts at most 75 steps. At 180 iron cells further legal moves cannot change the layout.

The three PPO checkpoints are separate designers on the same physical problem. The policy receives nine planes covering iron, field magnitude, structural boundaries, head position, remaining moves, remaining iron, previous move type, AT divided by 1,000 and the normalized relative permeability on iron (zero off iron). The greedy first play checks policy identity. Later actions maximize the legal logit plus Gumbel noise from NumPy's generator seeded by the ordered tuple of designer index, AT, play index and stream number. The streams 20261220–20261222 are identifiers. The additional stream is 20261223. Augmentation is off.

## Why a fast predictor can help

[Planning](plan.py) reads only the first 195 distinct paid masks, their measurements and stored controller states, the frozen exclusion set and the fixed predictor. It keeps the earliest action path to each mask and reconstructs the exact head and previous action. See the [protocol](protocol.md) for the three parent bands, search limits, ordering and two expansion waves. Repositioning and brush history matter, so the search state includes more than the mask. [The replay audit](audit_paths.py) checks every proposed continuation against the original controller.

For excitation fraction $a = AT / 1000$, let $y$ be the mean standardized output of the three frozen force heads. Each member receives the mask and excitation with spatial coordinates. The private configuration supplies the training mean $\mu$ and scale $\sigma$. Convert the ensemble mean once.

$$
\widehat{F} = \max(0, \exp(y\sigma + \mu + 2\log a)-0.01).
$$

The direct strategy ranks by this prediction. Local correction uses the measured parent's force plus the predicted change from parent to child. The third strategy draws five candidates uniformly without replacement from the same model-guided pool. It measures the contribution of final ranking. A separate unguided generator would be needed to isolate the effect of guiding the second wave.

## Cost and decision

For arm $A$ and stream $i$, the score $F_{A,i}$ is the maximum measured force among that arm's 200 paid layouts. This includes reset and intermediate designs. Reusing the same physical answer across arms saves computation. Each arm that requests that layout still incurs a charge. Within an arm the same layout at the same excitation is charged once. The model's predictions never count as solver measurements.

$$
\text{mean gain} = \frac{100}{n}\sum_{i=1}^{n}\left(\frac{F_{\mathrm{direct},i}}{F_{\mathrm{PPO},i}}-1\right).
$$

For example, in the fresh 500 AT run, PPO peaked at 55.73138168 N and the best completion reached 56.49415890 N. The paired change was +1.36866734%. At 625 AT the best fresh proposal was weaker than the already measured 73.73560230 N. Retaining the paid incumbent made that pair a tie. A decrease relative to PPO remains possible whenever PPO improves during its last five calls.

| Predeclared requirement | Observation | Outcome |
|---|---:|---|
| Positive primary mean vs PPO | +0.32124272% | Met |
| At least 5 of 9 primary wins | 4 | Missed |
| Positive primary mean vs random | +0.35215774% | Met |
| Positive mean vs PPO on 3 fresh checks | +0.45622245% | Met |

[The protocol](protocol.md) requires all four. Keep PPO as the default. Neither the fresh checks nor the development cases can supply a missing primary win. Exact re-solves test repeatability on this discretization. They leave physical accuracy, mesh convergence, another device and new training seeds open. The 625 AT repetition finding came after the experiment and motivates a new test.

## How to read the evidence

| File | What it answers |
|---|---|
| [runs.csv](results/runs.csv) | Each stream's prefix, best of five, retained maximum, candidate count, overlaps and per-worker planning time. |
| [summary.csv](results/summary.csv) | Win, tie and loss counts, mean, median and extremes of paired gains. |
| [excitation.csv](results/excitation.csv) | Means of forces by AT and mean paired percentage changes. The ratio of two group means can differ from the mean of ratios. |
| [accounting.csv](results/accounting.csv) | Which requests caused actual new executions. These counts depend on prior cache contents and evaluation order. |
| [confirmation.csv](results/confirmation.csv) | Independent empty-cache repeat measurements of the 14 distinct final s2 designs, indexed within excitation. |
| [prediction_errors.csv](results/prediction_errors.csv) | Raw predictor errors on the verified selections of each arm, counting repeated occurrences. |
| [diversity.csv](results/diversity.csv) | Repeated choices across s2 streams and differing bit positions within each selection. Moving one iron cell changes two positions. The last column compares winning masks with all 27 earlier 200-call PPO histories at any AT. |
