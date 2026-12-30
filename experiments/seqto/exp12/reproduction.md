# Reproduce Experiment 12

## Required inputs

Use Linux x86-64, CPython 3.12 with venv and a private working directory. The two private files are SeqTO_Experiment12.zip and the existing SeqTO_Offline_Kit.zip. No earlier experiment archives, network, GPU or Hugging Face account are needed. The kit supplies the pinned CPU wheels and FEMM binaries. Allow at least 4 GiB free for a fresh search and extra space for any parallel copies. Verify the archive digests against the [release checksums](checksums.sha256) in the GitHub branch. Keep native files and geometry outside Git.

The public summaries can be checked with Python 3.12 and NumPy alone, from the repository root.

~~~bash
T=experiments/seqto/exp12
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -B "$T/test12.py"
python3.12 -B "$T/verify12.py"
~~~

## Audit the saved run with zero new solves

Begin in the directory containing both ZIP files. Choose a new temporary directory for each execution. The audit verifies the packed data against the manifest, recreates the first selection and then rebuilds each subsequent selection from the recorded earlier waves. It validates the model and solution hashes, mesh, force ledger and repeats. The data for an earlier wave are the only new measurements available for planning later waves.

~~~bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
A="$PWD/SeqTO_Experiment12.zip"
K="$PWD/SeqTO_Offline_Kit.zip"
P=$(mktemp -d)
python3.12 -m zipfile -e "$A" "$P/archive"
cd "$P/archive"
sha256sum -c SHA256SUMS
T=experiments/seqto/exp12
python3.12 -I -B -S "$T/run12.py" --archive "$A" --kit "$K" --dest "$P/audit" --audit
cmp "$P/audit/results/calls.csv" "$T/results/calls.csv"
cmp "$P/audit/results/report.json" "$T/results/report.json"
~~~

A shorter check uses --preflight with a different destination. It stops after generating the initial 49 choices. Their SHA-256 must match [first.json](first.json). Source fields use 630 row-major, little-endian half-precision magnitudes divided by two after clipping to 2 T. Mask keys use the same 18 by 35 ordering with two trailing zero bits. The solver uses the negative of block integral 19 on armature group 5.

## Optional readback and model diagnosis

Continue from the extracted root after the audit. The readback opens temporary copies of stored answers in FEMM. It does not call magnetic analysis. The two diagnostic scripts use training.csv, the exact 523 masks, labels and fields from the Experiment 11 export, and three archived decision caches. The optimization itself uses only the policy weights and historical data listed in the protocol.

~~~bash
PY="$P/audit/venv/bin/python"
"$PY" -B "$T/readback12.py" --inputs "$P/audit/inputs" --work twelve --out "$P/readback" --workers 6
"$PY" -B "$T/test12.py" --base . --work twelve
"$PY" -B "$T/diagnose12.py" --base . --work twelve --out "$P/diagnosis"
"$PY" -B "$T/stability12.py" --base . --work twelve --out "$P/diagnosis"
~~~

Compare the diagnosis files with results/support.csv, stability.csv and refits.csv. Allow 1e−9 N variation for linear algebra across machines. The optional plot requires Matplotlib. The packed answers restore losslessly into a new directory with about 2 GiB free.

~~~bash
python3.12 -B "$T/plot12.py" --work twelve --out "$P/figure.png"
python3.12 -I -B -S experiments/seqto/exp9/fields9.py --restore --work twelve --dest "$P/native"
~~~

## Run a new experiment only when a new budget is available

The following command spends **200 fresh solves**. It uses blank output directories. Each solve writes a charge before analysis. Never retry a failed charged call. The first selection must match the original fingerprint. Subsequent choices depend on fresh results, so numerical differences that reorder leaders can change later waves. Timing values and hashes of files containing them will vary.

~~~bash
python3.12 -I -B -S "$T/run12.py" --archive "$A" --kit "$K" --dest "$P/new" --run --workers 8
~~~

## Adapting to a different problem

Keep the budget ledger, separation of planning and measurement, saved-solution checks and parent-relative reporting. Replace the brush rules, topology domain, material budget, geometry indexing, excitation, force integral, mesh fingerprint, and field encoding for the new device. Refit the model using paired transitions from that problem, with related layouts kept together in held-out tests. Fix a baseline and search rules before new solves. Multi-edit additivity and the proposed stability test need independent validation on the new task.
