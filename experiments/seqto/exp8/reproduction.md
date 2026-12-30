# Reproduce Experiment 8

Run these commands from the directory holding this document. The private numerical archive contains a matching copy at experiments/seqto/exp8. Use the matching revision throughout the replay.

## Check the published numbers

Only Python's standard library is needed for these commands. The tests check call counts, minimum distance, tie handling, recentering and confirmation failures. The checker recomputes each group's best and the record decision from the published data.

```bash
python3.12 -E -s -B -S test8.py -v
python3.12 -E -s -B -S verify8.py
```

## Verify the private archive without running a solver

Use a private folder containing SeqTO_Experiment8.zip. Keep this file and any extracted models outside a public checkout.

```bash
set -eu
umask 077
PRIVATE="$HOME/seqto-private"
FILE="$PRIVATE/SeqTO_Experiment8.zip"
TEMP=$(mktemp -d)
python3.12 -m zipfile -e "$FILE" "$TEMP/archive"
(cd "$TEMP/archive" && sha256sum -c SHA256SUMS)
python3.12 -E -s -B -S verify8.py --prior "$TEMP/archive/prior" \
  --work "$TEMP/archive/study" --out "$TEMP/rebuilt"
for f in results/*.csv
do
  cmp "$f" "$TEMP/rebuilt/$(basename "$f")"
done
```

This verifies the four selection fingerprints, prior inputs, all models, the 200 charge and result records, group ownership, measured field samples used for ranking, both rounds of shortlists, the winner from each group and the repeat force and field. The verifier hashes solutions present in the archive and requires a matching mesh for all five final confirmations. It uses the archived predictions for the two local rankings. Use Matplotlib to regenerate the design comparison.

```bash
python3.12 -B figure8.py --work "$TEMP/archive/study" --results results --out "$TEMP/compare.png"
```

## Reconstruct the search from the private weights

Use an isolated Linux x86-64 environment with CPython 3.12, venv and the system libraries for the original FEMM 5 binaries. Keep the existing SeqTO_Offline_Kit.zip in the same private folder. Its SHA-256 is 2b75996d8416de0f786488d0b070ce76b0de80dddb9115d4cebfdace99745240. The runner checks all 77 files from the kit and nine pinned prior inputs. It installs the supplied Python wheels offline. The rest of the prior study archives are unnecessary.

Choose one mode per new private destination. Preflight uses no FEMM calls. It simulates all 10,000 plays with the three saved policies, reconstructs the five starts and checks their fingerprints. The supplied runner processes policies sequentially. The recorded run used separate processes in parallel, with the same stream per policy.

```bash
KIT="$PRIVATE/SeqTO_Offline_Kit.zip"
python3.12 -I -B -S run8.py --kit "$KIT" --archive "$FILE" \
  --dest "$TEMP/starts" --preflight
```

Audit also uses zero FEMM calls. It recreates every shortlist and only then exposes that phase's archived measurements to the next phase. The additional path check replays every distinct recorded action sequence, checks duplicates against their recorded endpoint and enforces the exclusion history.

```bash
python3.12 -I -B -S run8.py --kit "$KIT" --archive "$FILE" \
  --dest "$TEMP/audit" --audit
"$TEMP/audit/venv/bin/python" -E -s -B paths8.py --inputs "$TEMP/audit/inputs" \
  --prior "$TEMP/archive/prior" --work "$TEMP/archive/study"
```

The full rerun below uses **200 additional FEMM executions**. Allow at least 4 GiB free. The eight workers each use fresh solver sessions with local port 50100 plus the zero-based call index, stepping by 200 on busy ports. Reduce workers for smaller machines. A matching locked plan is required before each batch. The solver records each charge before analysis. A charged call without a result stops execution. Never discard such calls when reporting a budget.

```bash
python3.12 -I -B -S run8.py --kit "$KIT" --archive "$FILE" \
  --dest "$TEMP/native" --workers 8
for f in results/*.csv
do
  cmp "$f" "$TEMP/native/results/$(basename "$f")"
done
```

Preserve any differences on a new machine. Start with the earliest changed fingerprint. CPU or library differences may alter scores, field samples or masks. Compare action traces and measured forces before accepting numerical agreement. Do not update the reference locks to force a match.

## Transfer to another device

Define the new material budget, geometry and controller. Replace all C-core-specific constants, mesh, excitation, units and force extraction. Train or validate the policy and the field and force networks for the new device. Rebuild the exclusion archive. Revisit the separation threshold, neighborhood limits and low-field preference using data independent of the intended test. Freeze every choice before measuring new shortlists. Keep the costs of model training, prediction, field solves and verification separate.
