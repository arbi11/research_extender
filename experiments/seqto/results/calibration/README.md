# Correcting force predictions on newer PPO layouts

[Run instructions](../../README.md#run-checks-from-this-directory) · [Source](../../calibration.py)

## What was fitted

Each of three folds holds out one PPO designer. Before fitting any correction, we discarded every mask seen under more than one designer at any excitation. That removed 208 of 5,838 logged observations. The remaining 5,630 observations contain 4,576 distinct iron masks. Each mask and excitation combination occurs once. This separation applies to the new calibration models. We cannot rule out overlap with the original surrogate's older training data. The split differs from an earlier analysis that excluded members of the original training pool.

- **frozen** uses the recorded force prediction.
- **AT_multiplier** rescales that prediction by the median ratio of true to predicted force for the same excitation among the two training designers.
- **residual** regresses the log ratio of FEMM to predicted force on excitation, predicted force, iron count and predicted force divided by squared excitation in thousands of ampere-turns.
- **residual_spatial** adds mean occupancy in each of 42 disjoint 3-by-5-cell blocks of the iron mask.

Both regressions use 128 extremely randomized trees, a minimum of eight observations per leaf and all features at each split. No tuning was performed. Both multiply the original force estimate by the exponential of the predicted log ratio.

## Reading the output

The high-excitation cases use 375, 500 and 625 ampere-turns. An elite layout reaches at least 90% of the original designer and excitation case maximum, as judged by FEMM. That label is used for evaluation only. The two other-layout slices exclude forces at or below 0.5 N. The all_high slice keeps every retained high-excitation layout. Pooled median error gives each observation equal weight. Mean case scores weight cases equally.

- **folds.csv** lists the training and test counts and each fitted multiplier.
- **designers.csv** shows the held-out error by designer.
- **cases.csv** breaks results down by designer and excitation.
- **summary.csv** aggregates the results. Regret is the percentage force shortfall of the model's highest-ranked layout against the best available FEMM result within the specified slice. Use all_high for selection across entire logged pools.
- **shortlists.csv** gives the exploratory selection experiment. Within each entire high-excitation pool, sort by corrected prediction and break ties by mask. Among the first k candidates measure the best already observed FEMM score. Shortfall equals 100 times one minus that score divided by the best FEMM score in the retained pool.

The shortlist experiment followed the calibration analysis. A five-layout shortlist and a ten-layout shortlist both looked promising with spatial features. Selecting a single layout did not improve on average. Testing this idea prospectively would require generating fresh candidates and charging any FEMM calls used to generate them. These logs capture correlated observations from three designers at familiar excitations, so generalization to new devices or excitation levels remains untested.
