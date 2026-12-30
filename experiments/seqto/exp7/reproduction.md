# Reproduce Experiment 7

Run these commands in the directory containing this document. Use the pinned checkout or the matching copy inside the private ZIP. The first two commands use the Python standard library only.

```bash
python3.12 -E -s -B -S test7.py -v
python3.12 -E -s -B -S verify7.py
```

The ledger includes the ranking, material donor ID, predicted force, measured force and mesh information for paired comparisons. The donor IDs are assigned in first appearance order. All forces are in newtons on the half model. The mesh column gives the specified block size in millimeters. Actual triangle counts come from the solution files.

## Reconstruct the archived measurements

Put SeqTO_Experiment7.zip in a private folder. To rerun the original solver, also keep the original SeqTO_Offline_Kit.zip there. Keep both archives away from public source control.

```bash
set -eu
umask 077
PRIVATE="$HOME/seqto-private"
FILE="$PRIVATE/SeqTO_Experiment7.zip"
TEMP=$(mktemp -d)
python3.12 -m zipfile -e "$FILE" "$TEMP/archive"
(cd "$TEMP/archive" && sha256sum -c SHA256SUMS)
python3.12 -E -s -B -S verify7.py --prior "$TEMP/archive/prior" \
  --work "$TEMP/archive/study" --out "$TEMP/rebuilt"
for f in results/*.csv
do
  cmp "$f" "$TEMP/rebuilt/$(basename "$f")"
done
```

The checker aligns the locked shortlists, 200 charge records, 200 model inputs, solver readings, repeats and mesh statistics. It compares air-gap triangles by centroid within the fixed strip from x = 0 to 15 mm and y = 26 to 27 mm. It checks the archived solution hashes where solutions are retained. FEMM can rewrite mesh sizes using 17 significant digits, which the checker permits only in the specified size field. Each charge hashes the input before this formatting change. Use Python with Matplotlib to recreate the comparison image.

```bash
python3.12 -B figure7.py --work "$TEMP/archive/study" --results results --out "$TEMP/comparison.png"
```

## Regenerate the shortlists or run new simulations

Use Linux x86-64, CPython 3.12, venv and system libraries compatible with the original headless FEMM 5 binaries. The verified kit has SHA-256 2b75996d8416de0f786488d0b070ce76b0de80dddb9115d4cebfdace99745240. The wrapper checks the 77 kit files and eight prior inputs. It installs pinned wheels offline and replays all 522 paths before checking eligibility and both ranked shortlists. The preflight uses about 2 GiB of free working space and does not call FEMM.

```bash
python3.12 -I -B -S run7.py --kit "$PRIVATE/SeqTO_Offline_Kit.zip" \
  --archive "$FILE" --dest "$TEMP/plan" --preflight
```

The next command incurs **200 new solver executions**. Use a fresh directory with at least 4 GiB free and local ports 49740–49939 available. The original run used two workers for paired checks and eight for the search. The wrapper applies a single worker limit to all phases. Assignment is independent of ranking. If resource constrained, use one or two workers.

```bash
python3.12 -I -B -S run7.py --kit "$PRIVATE/SeqTO_Offline_Kit.zip" \
  --archive "$FILE" --dest "$TEMP/native" --workers 6
for f in results/*.csv
do
  cmp "$f" "$TEMP/native/results/$(basename "$f")"
done
```

Compare the locked hashes before spending any solver calls. Preserve differences across machines for inspection. A phase that stops before a charge can be resumed with solve7.py against the same inputs and work directory. Completed records must match. A charge without a result stops the process for inspection. Never disguise a new execution as an old charge.

To transfer this method, supply the new device's solver and controller, confirm its mesh and force convention, retrain or validate its force predictor, and use a field measured on the starting design. Specify the geometry constraints and mesh tolerances for that device before testing. The C-core cell locations, 80/20 weights and 0.01 N screen are choices for this single experiment.
