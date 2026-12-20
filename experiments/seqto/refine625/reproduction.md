# Reproduce the C-core result

Start in the directory containing this file. Use the folder layout in this branch or the bundled copy inside the private archive. The small public checks only use the Python standard library.

```bash
python3.12 -E -s -B -S test_checks.py -v
python3.12 -E -s -B -S validate.py
```

These read the public ledger and checks. The files include the force of every paid selection, counts of material cells, the local radius from the current anchor and the number of moves. Exact masks, field samples, the FEMM models and trajectories stay in the private archive.

## Verify the original measurements without a solver

Set PRIVATE to the directory holding the archives. Use a new temporary directory for each replay. The ZIP includes a checksum catalog, a winner manifest, the saved models and their field solutions. In the private tree, native3/0 contains the baseline and native3/1 contains the winning design.

```bash
set -eu
umask 077
PRIVATE="$HOME/seqto-private"
FILE="$PRIVATE/SeqTO_625AT_Refinement.zip"
TEMP=$(mktemp -d)
python3.12 -m zipfile -e "$FILE" "$TEMP/archive"
(cd "$TEMP/archive" && sha256sum -c SHA256SUMS)
python3.12 -E -s -B -S validate.py --work "$TEMP/archive/study" --out "$TEMP/rebuilt"
for f in results/*.csv
do
  cmp "$f" "$TEMP/rebuilt/$(basename "$f")"
done
```

The replay checks the published locks, duplicate charges, solver session logs, ordered cache rows, rated current in the two confirmation files, their steel placements, and the two independent forces. The archived data plot can be recreated with Matplotlib by running `python figure.py --work "$TEMP/archive/study" --out "$TEMP/plot.png"`.

## Offline rerun

Use a private Linux x86-64 environment with CPython 3.12, venv, the system libraries for FEMM 5 and enough free space for the kit and solver files. The private offline kit SHA-256 is `2b75996d8416de0f786488d0b070ce76b0de80dddb9115d4cebfdace99745240`. It supplies the book, solver binaries, three network weights, s2 policy, starting cache and offline wheels. Only the supplemental mask list from the refinement ZIP is needed by the native run. The private files stay outside the checkout. The script checks all 77 kit hashes and installs the supplied wheels with no index. The native solver uses local ports 49610–49617.

```bash
python3.12 -I -B -S run.py --kit "$PRIVATE/SeqTO_Offline_Kit.zip" \
  --archive "$FILE" --dest "$PRIVATE/refinement-replay-01" --workers 8
```

To check the environment and recover the ten cached forces without starting the search or FEMM, add `--preflight` and choose a separate destination. This mode uses the saved prediction table.

Full reconstruction runs [imagination](imagine.py), [selection](select_local.py), [native FEMM evaluation](measure.py), [independent path replay](paths.py) and [ledger validation](validate.py). Each pass requires a matching selection fingerprint before new FEMM calls. A different CPU or library can change the final digits of a score. Preserve divergent output and compare sorted keys, actions and measured forces before claiming agreement. Do not silently change a lock.

## Apply the method to another problem

1. Define the geometry grid, material and current units, legal controller, solver, physical target and charge rule. Rebuild the exclusion list and isolate caches for that problem.
2. Supply a compatible policy and predictor validated at the intended loading. Here the inputs include the field and permeability planes. The network predicts both force and flux. The physical geometry rules supply the transition.
3. Replace the brush and boundary rules, grid size and 180-cell constraint in the neighborhood generator. Check that every proposed design has a legal construction path from reset. The bend at (8, 23) and the allocation of the first 100 calls are specific to this C-core.
4. Freeze the score, budget, anchor recovery procedure, selection rules and tolerances before new solver labels. Keep prediction-only work, cached charges, new field solves and validation repeats separate. Report recovery and discovery separately.
5. Use independent streams and mesh sensitivity checks before generalizing a small difference. This record attempt does not establish performance on a different machine geometry or field discretization.
