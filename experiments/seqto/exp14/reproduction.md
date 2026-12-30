# Reproduce Experiment 14

## Public check

From the repository root with CPython 3.12, these checks require only the standard library. They reconstruct all decisions from the published predictions, verify the saved prediction and decision hashes, recalculate both reports and check the four confirmation targets. The decision hashes were recorded after the starting fields became available. They are separate from the [premeasurement commit](https://github.com/arbi11/research_extender/commit/1255b5db010a9233105498274c8f64542fa93ef2) covering the candidate and model fingerprints.

~~~bash
T=experiments/seqto/exp14
python3.12 -B "$T/test14.py"
python3.12 -B "$T/report14.py"
python3.12 -B "$T/diagnostics14.py"
~~~

## Complete private replay

Use SeqTO_Experiment14.zip and the existing SeqTO_Offline_Kit.zip. Compare their SHA-256 values with [checksums.sha256](checksums.sha256) from the published commit before extraction. The kit contains native executables. Only use the trusted copies. The new archive contains all earlier data required here, including 400 full-precision vector arrays from Experiments 12 and 13. Keep both archives private.

Use Linux x86-64 with CPython 3.12, venv, Bash and GNU utilities. Allow 4 GiB free after downloading. The run used CPython 3.12.16, NumPy 2.3.5 and the kit's FEMM 5 binaries. Local loopback sockets and the native binary dependencies must work. No GPU, network downloads, hosted account, new magnetic solves or older experiment archives are required for the replay. Start in the folder holding both ZIPs.

~~~bash
set -eu
umask 077
K="$PWD/SeqTO_Offline_Kit.zip"
P=$(mktemp -d)
python3.12 -m zipfile -e SeqTO_Experiment14.zip "$P/archive"
cd "$P/archive"
T=experiments/seqto/exp14
bash "$T/replay14.sh" "$K" "$P/audit"
~~~

The script verifies archive contents against SHA256SUMS, installs the bundled NumPy wheel offline, refits the models, reconstructs all requests, checks action paths, solver charges, mesh and solution hashes, and recalculates the reports. It calls the postprocessor on temporary copies of all 200 native solutions, compares group 5 force and the 630 original stored field magnitudes per call, and checks every recomputed vector array against the saved array. A byte difference stops the replay. Floating point libraries on other CPUs can produce small numerical differences. Inspect the first differing artifact before relying on the result.

## Files and optional checks

- Public results/calls.csv uses sequential IDs. Stages 1, 2, 3 and 5 denote parents, crossed edits, peak search and confirmations. Stage 4 was unused. The search score is a predicted change from the incumbent. Public results/paired.csv is a table of 28 within-parent comparisons. A policy call of 0 means stay. Predictions are gains in newtons. The two rank columns in results/ranks.csv contain only the winners by field magnitude.
- Private fourteen/choices.csv holds mask keys and controller actions. Private fourteen/paired.csv is the raw 200-row solver ledger. fourteen/paired/NNN holds each charge, result and native model. fourteen/fields retains the exact decimal nodal potentials and a shared mesh. The examples folder has directly openable copies for calls 013, 079, 080, 150 and 197.
- The grid is indexed [x,y] in FEMM coordinates, shape 18 × 35. Cell centers are (x+0.5,y+0.5) mm. Keys pack these 630 bits in row-major order, high bit first with two trailing zero bits. The legacy scalar field stores half-precision values capped at 2 T then divided by 2. Each private flux array is float64 in tesla with Bx, By on the last axis, with no cap. The procedure in flux14.py also reads the historical archives if their full native solutions are available.
- first.json pins the proposals and rounded weights. stage2_lock.json includes model decisions. Later locks reference the prior stages, including elapsed times, which will differ on a fresh execution.

To restore all .ans files and their matching .fem files, allow another 1.4 GiB. Figure regeneration uses a separate environment with Matplotlib 3.10.8 and NumPy. Neither step requires a magnetic solve.

~~~bash
python3.12 -B experiments/seqto/exp9/fields9.py --restore --work fourteen --dest "$P/native"
python3.12 -B "$T/plot14.py" --work fourteen --out "$P/summary.png"
~~~

## A separately authorized fresh run

Run the following command **only for a new budget of 200 magnetic analyses**. Use the same shell after the private replay and a new destination. The generator reads the historical files and first lock. It ignores the saved Experiment 14 outcomes. For a proposal check with no solves substitute --preflight for --run in a fresh destination. The solver records a charge before analysis. Do not automatically retry an incomplete charged call.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P/audit/venv/bin/python" -B "$T/run14.py" --base . --inputs "$P/audit/inputs" --work "$P/new" --run --workers 8
~~~

## Transfer to another device

Keep the paired menus, equal material constraint, held-out outcomes, explicit stay choice, premeasurement commitments, confirmation budget and matched reporting. Replace the controller, admissibility checks, material encoding, field grid and axes, solver settings, force integral and historical exclusions. Refit all regressions on the new problem and compare them with the prespecified higher-field vacancy and lower-field donor rule. Separate high-performing starts from damaged designs. Validate physical accuracy with a mesh study before treating numerical gains as engineering improvements.
