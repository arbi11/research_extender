# Reproduce Experiment 9

Start in the directory containing this file, either in a matching checkout or under experiments/seqto/exp9 in the private archive. Use the adjacent modules from the same revision. The public code and summaries contain no full design masks.

## Check the numbers without FEMM

Use CPython 3.12. These commands use the standard library. They check the pair ledger, recompute all five summary files and print the separate exploratory field comparison.

```bash
python3.12 -E -s -B -S test9.py -v
python3.12 -E -s -B -S verify9.py
python3.12 -E -s -B -S explore9.py
```

## Check all 200 saved solutions without a new solve

Place SeqTO_Experiment9.zip in a private directory outside the checkout. The commands below use a fresh location, check every file and compare all six rebuilt CSVs byte for byte.

```bash
set -eu
umask 077
PRIVATE="$HOME/seqto-private"
FILE="$PRIVATE/SeqTO_Experiment9.zip"
TEMP=$(mktemp -d)
python3.12 -m zipfile -e "$FILE" "$TEMP/archive"
(cd "$TEMP/archive" && sha256sum -c SHA256SUMS)
python3.12 -E -s -B -S verify9.py --prior "$TEMP/archive/prior" \
  --work "$TEMP/archive/study" --out "$TEMP/results"
for f in results/*.csv
do
  cmp "$f" "$TEMP/results/$(basename "$f")"
done
```

The verifier checks the 14 prior files, sample fingerprints, pair orientation, random draw, coil current, steel labels, model template, charge and result records, field encoding, mesh and solution hashes. It reconstructs every answer file in memory and uses the recorded force readings. Preflight below also reconstructs the population and replays the action paths from reset.

To inspect all solutions directly in FEMM 5, restore the native files to a fresh directory with 2 GiB free. Each numbered folder corresponds to a call in the ledger. To redraw the figure, use Python with Matplotlib installed.

```bash
python3.12 -I -B -S fields9.py --restore --work "$TEMP/archive/study" --dest "$TEMP/restored"
python3.12 -B figure9.py --work "$TEMP/archive/study" --results results --out "$TEMP/pairs.png"
```

## Regenerate the selection offline

Use Linux x86-64, CPython 3.12 with venv, and the system libraries needed by the supplied FEMM 5 toolchain. Place the existing SeqTO_Offline_Kit.zip in the same private directory. Its SHA-256 is 2b75996d8416de0f786488d0b070ce76b0de80dddb9115d4cebfdace99745240. The runner checks the 77 kit files and installs the bundled wheels offline. Earlier experiment archives are unnecessary. The runner reads only the 14 pinned inputs from the Experiment 9 ZIP. The new measurements are excluded from this step.

Preflight needs a new destination with 2 GiB free. It rebuilds the 2,452 eligible pairs, samples 100, verifies 200 paths and compares both output hashes with lock.json. This uses **zero solver calls**.

```bash
KIT="$PRIVATE/SeqTO_Offline_Kit.zip"
python3.12 -I -B -S run9.py --kit "$KIT" --archive "$FILE" \
  --dest "$TEMP/plan" --preflight
```

## Optional full numerical replication

The command below incurs **200 additional FEMM solves** on a successful run. Allow at least 4 GiB free at a fresh destination. Use 1 to 8 workers. Each call tries a distinct local port starting in 50500–50699, incrementing by 200 if busy. A charged call without a result requires inspection. Retain all charges in the budget. Keep the private inputs and generated designs outside the public repository.

```bash
python3.12 -I -B -S run9.py --kit "$KIT" --archive "$FILE" \
  --dest "$TEMP/native" --workers 8
for f in results/*.csv
do
  cmp "$f" "$TEMP/native/results/$(basename "$f")"
done
```

If a different machine gives a numeric discrepancy, preserve both ledgers. Compare the selection hashes, model hashes, actual mesh and per-pair differences before interpreting the result. The decision tolerance in the protocol applies to paired force differences only.
