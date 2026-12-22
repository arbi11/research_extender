# Field supervision with held-out PPO designers

[Run instructions](../../README.md#run-checks-from-this-directory) · [Source](../../field_probe.py)

## Question and sample

Can spatially organized flux targets improve a small network’s prediction of FEMM force on layouts proposed by a different policy? This controlled auxiliary-loss experiment uses the real FEMM records available in three Experiment 2C control caches. The data reflect shortlisted candidate layouts from those paths, including candidates that were never selected. No new FEMM solves were performed. This study tests direct supervision and leaves JEPA and action-conditioned planning untested.

All 5,052 records passed consistency checks on mask size, iron count, recorded excitation, force positivity, field size and finite range. The bytes represent little-endian half-precision clipped field magnitude divided by two. Decoding and multiplying by two restores tesla up to the stored 2 T cap. About 0.20% of field cells are at that cap.

There are 4,957 unique layout–excitation combinations and 4,702 unique geometries. Each fold tests one complete designer cache. From the other two caches, remove all rows whose masks occur in the test cache at **any** excitation, then deduplicate exact layout–excitation combinations. Separate test folds can share some geometries. Nearby masks can remain in training and the held-out data are correlated. Treat the three designers as distinct evaluations, and the seeds as sensitivity checks.

## Fixed design

Every model receives the same 630 binary cells in row-major order plus scaled excitation. The common trunk has 96 and 48 ReLU units and a linear force output. The training force target is log(force in N + 0.01) − 2 log(ampere-turns / 1,000), standardized with training-fold statistics. The inverse transformation gives predicted force in N, clipped below at zero. No field is present at inference.

- **force_only** learns force by mean squared error.
- **sorted_field** adds a target with 42 entries. Sort the 630 field values in each layout and average successive groups of 15. This retains the distribution and discards locations.
- **spatial_field** adds a 6 × 7 map of local means. Each output averages a contiguous 3 × 5 tile of the original 18 × 35 field.
- **shuffled_spatial** uses the same spatial target assigned to a randomly permuted training layout at the same excitation. This preserves the excitation signal while breaking most layout–field correspondence.

Each auxiliary target is standardized by output channel on training data. Its channel-mean squared error has weight one in the total loss. Initialization and batch order match within each seed. All models train for 80 epochs with batches of 128 and Adam at a cosine-decayed rate starting at 0.002. Seeds are 41, 42 and 43. No tuning or checkpoint selection on the test data.

## Reading the scores

The primary metric is median absolute percentage error on test rows with FEMM force over 0.5 N. The 90th percentile uses those same rows. The high-force subset includes test layouts within 10% of each test designer’s best force in this cache at each of 375, 500 and 625 AT. These cache maxima may differ from the best finished PPO designs. The pair diagnostic compares layouts at the same excitation and iron count with Hamming distance 1–18 and a force gap exceeding 1% of the larger force, which must be at least 0.05 N. Ties in predicted force receive half credit.

Each fold–seed scalar is one observation in the macro mean. Averages of medians represent a typical fold and seed, not a pooled median. Absolute percentage errors are lower-is-better. Pair accuracy is higher-is-better. Pair counts are heavily dependent and should not be treated as independent samples for a significance test.

## Exploratory additional control

After the original four-arm run, we reran those arms and added shuffled_sorted, which assigns the sorted targets using the same within-excitation permutation as shuffled_spatial. Its 5.19% force error and 73.60% pair accuracy compare with 4.18% and 78.39% for the unshuffled counterpart. Sorted supervision beat this shuffled control on ranking in eight comparisons and tied in one.
