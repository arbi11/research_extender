# Experiment 10 reproduction

Start in experiments/seqto/exp10. The first three commands only need CPython 3.12. They run the statistical unit tests, recompute the results from the public ledger, and check sensitivity to family composition.

~~~bash
python3.12 -E -s -B -S stats10.py --self-test
python3.12 -E -s -B -S verify10.py
python3.12 -E -s -B -S sensitivity10.py
~~~

## Audit all 200 solutions with zero new solves

Use a private location outside the checkout. Keep extracted masks, field data and weights private.

~~~bash
set -eu
umask 077
PRIVATE="$HOME/seqto-private"
TEMP=$(mktemp -d)
A="$TEMP/archive"
python3.12 -m zipfile -e "$PRIVATE/SeqTO_Experiment10.zip" "$A"
(cd "$A" && sha256sum -c SHA256SUMS)
python3.12 -E -s -B -S verify10.py --prior "$A/prior" --nine "$A/nine" \
  --work "$A/study" --out "$TEMP/checked"
cmp results/report.json "$TEMP/checked/report.json"
cmp results/pairs.csv "$TEMP/checked/pairs.csv"
~~~

The verifier checks both draw fingerprints, exclusions against Experiment 9, prior file hashes, exact sample, current, iron labels, native models, charges and results, field encoding, solution digests and common mesh. It uses the original logged force readings. To write all answer files to disk, allow another 2 GiB. Each directory is a call ID. Matplotlib is only needed for plots.

~~~bash
python3.12 -I -B -S ../exp9/fields9.py --restore --work "$A/study" --dest "$TEMP/restored"
python3.12 -B figure10.py --pairs results/pairs.csv --out "$TEMP/experiment10.png"
python3.12 -B ../geometry/figure.py --out "$TEMP/geometry.png"
~~~

## Regenerate the draws and replay every selected action

Use Linux x86-64, CPython 3.12 with venv and the system libraries for the supplied headless FEMM toolchain. The existing private SeqTO_Offline_Kit.zip has SHA-256 2b75996d8416de0f786488d0b070ce76b0de80dddb9115d4cebfdace99745240. The runner checks its 77 files and uses local wheels. Only 14 pinned prior inputs are extracted from the second ZIP. Either experiment archive contains them. No outcome from the current study enters sampling.

~~~bash
KIT="$PRIVATE/SeqTO_Offline_Kit.zip"
FILE="$PRIVATE/SeqTO_Experiment10.zip"
python3.12 -I -B -S run10.py --kit "$KIT" --archive "$FILE" --dest "$TEMP/plan" --preflight
~~~

Preflight needs 2 GiB free. It rebuilds both samples, the eligible frame, exclusions and action paths. **Zero new solver calls.** The resulting environment can run the [offline navigation replication](../geometry/README.md).

~~~bash
PY="$TEMP/plan/venv/bin/python"
"$PY" -E -s -B ../geometry/test_geometry.py -v
"$PY" -E -s -B ../geometry/reproduce.py --pilot "$A/pilot" --out "$TEMP/retrained"
~~~

## Optional fresh numerical replication

The next command requests **200 new FEMM solves**. It is unnecessary for training or validating the archived solutions. Use a fresh destination with 4 GiB free and between one and eight workers. Each call initially attempts a different local port in 50900–51099, stepping by 200 if occupied. A charged failure must be retained in the budget. Inspect it before taking any further action.

~~~bash
python3.12 -I -B -S run10.py --kit "$KIT" --archive "$FILE" --dest "$TEMP/native" --workers 8
cmp results/pairs.csv "$TEMP/native/results/pairs.csv"
cmp results/report.json "$TEMP/native/results/report.json"
~~~

Preserve any numerical differences across machines. Compare the draw, model digests, mesh and per-pair forces. Small changes near the 1 T boundary can change a decision.
