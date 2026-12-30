# Experiment 11 · Does a learned distance help choose a stronger electromagnet?

22 December 2026. Offline reanalysis at 625 AT. These designs were measured for earlier studies. This protocol locks the comparisons before computing the new navigation results. It does not create a fresh prospective sample.

## Hold out complete search families

Use 195 distinct Experiment 8 designs and 200 each from Experiments 9 and 10. All 595 have 180 iron cells, force and a 630-point field grid. Use the stored family assignments A–E. For Experiment 8 this preserves the branch of the original search. For Experiments 9 and 10 it preserves the nearest-start assignment ignoring the prescribed edit.

Hold out each family once. Remove that family's measured and proposed masks, including duplicate proposals, from all learning. Also exclude every training or pretraining layout one iron relocation from any measured test layout. Fit a fresh JEPA per fold and seed (11, 23, 47) with the architecture and training constants of the geometry pilot. Use only the remaining measured one-relocation transitions and earlier pool parent-child transitions. Force and field labels are unavailable to JEPA. Use the same measured training nodes for all force and field fits. See folds.json for counts and hashes.

## What to compare

An edit changes one occupied cell to air and one air cell to iron. The straight segment between binary masks is a mathematical relaxation. Only its endpoints must be legal. Use lengths of that fixed segment, without a geodesic search. Let x be the 288-dimensional occupancy in the design window and u the signed edit. The raw metric gives length one for every relocation, with squared speed u dot u divided by two.

Use a Gaussian kernel exp(−squared Euclidean distance / 8) and ridge 0.01 on the centered training targets to predict the local field grid B(x) and force F(x). The grid uses archived field magnitudes in tesla, capped at 2 T. For each output, compute squared speed along a path as the squared norm of its Jacobian applied to u. For JEPA use the normalized 64-dimensional encoder, once per seed. Normalize each output speed squared by its own mean over training edges and path positions. Use five-point Gauss–Legendre quadrature. Use a positive 5% raw metric floor and 95% of the normalized component or equal-weight component average before taking the square root. Average JEPA squared speeds over seeds.

Main distances are raw, JEPA, field and joint (field plus force). Secondary controls are force alone and the hybrid of all three learned components. A distance has no sign. For each start, use a common ridge estimate of signed force change fitted on raw training edits. Multiply its predicted change by each candidate length. All distances give the same stay decision. Also test direct differences of the trained kernel force predictions as a separate control, without the common direction rule. Report best available results with hindsight.

## Endpoints

Within a held-out family link every measured pair differing by one relocation. Only starts with at least two eligible alternatives participate in navigation. Pick the highest positive score or stay. Break ties by smallest target mask key. No solver feedback or sequential tuning. Each eligible start gets one vote in its family. **Primary contrast** is joint minus raw mean one-step force gain, giving each family equal weight. Report family-specific differences, start-weighted means and changes when omitting each family. Repeat after removing the (14, 8) to (8, 23) edit in both directions. Test whether larger lengths rank larger absolute force changes and field RMS changes by within-family Spearman correlation over distinct edges. The raw length is constant, so its correlation is undefined.

Sensitivity checks may compare quadrature precision, seed stability and unchanged ranking decisions. Keep exploratory findings separate. These are related starts sharing neighbors and only five groups. No inference of intrinsic curvature, global optimality or independent trials. Zero new solver calls.
