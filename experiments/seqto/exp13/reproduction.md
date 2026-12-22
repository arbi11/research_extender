# Reproduce Experiment 13

## Files and machine

Use the private SeqTO_Experiment13.zip and existing SeqTO_Offline_Kit.zip. The [release digests](checksums.sha256) on GitHub identify the files. The archive contains the earlier measured data, model, selection code and complete saved run needed here. No older experiment ZIP, GPU, network or Hugging Face session is needed. Keep design masks and native files outside the public repository.

Use Linux x86-64 and CPython 3.12 with venv. The kit includes the native FEMM tools and pinned offline CPU wheels, including NumPy 2.3.5. Use an isolated directory and allow 4 GiB free after copying the ZIPs, plus 2 GiB if restoring native copies. The optional figures use Matplotlib 3.10.8 and NumPy. The public summary alone needs Python 3.12 and NumPy.

~~~bash
python3.12 -B experiments/seqto/exp13/test13.py
python3.12 -B experiments/seqto/exp13/verify13.py
~~~

## Replay without new analyses

Start in the directory holding the two ZIP files. Use the same shell for this sequence and the optional checks. The wrapper creates a fresh Python environment, verifies the kit and input fingerprints, regenerates all selections and checks the 200 stored solutions. It uses previous stage outcomes only after their requests have been reconstructed. A shorter --preflight mode in a different fresh destination checks the first 80 selections.

~~~bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
A="$PWD/SeqTO_Experiment13.zip"
K="$PWD/SeqTO_Offline_Kit.zip"
P=$(mktemp -d)
python3.12 -m zipfile -e "$A" "$P/archive"
cd "$P/archive"
sha256sum -c SHA256SUMS
T=experiments/seqto/exp13
python3.12 -I -B -S "$T/run13.py" --archive "$A" --kit "$K" --dest "$P/audit" --audit
for f in calls.csv paired.csv report.json
do
    cmp "$P/audit/results/$f" "$T/results/$f"
done
~~~

## Independent checks

The menu checker enumerates all single moves using square dilation to reconstruct allowable brush coverage and the same path certifier. The tests recalculate leave-one-start-out results and independently reconstruct all influential refits. The context analysis reads the three older caches for comparison. The readback opens temporary copies of solved answers in the FEMM postprocessor and never starts a magnetic analysis.

~~~bash
PY="$P/audit/venv/bin/python"
"$PY" -B "$T/checkmenus13.py" --inputs "$P/audit/inputs" --base . --work thirteen
"$PY" -B "$T/test13.py" --base . --work thirteen
"$PY" -B "$T/context13.py" --base . --work thirteen --out "$P/context"
"$PY" -B experiments/seqto/exp12/readback12.py --inputs "$P/audit/inputs" --work thirteen --out "$P/readback" --workers 6
cmp "$P/readback/readback.csv" readback/readback.csv
~~~

## Native data and figures

The private thirteen/paired.csv is the raw solver ledger. The public results/paired.csv is the 80-row comparison. Match by call number. Keys are 630 bits in row-major order, packed most significant bit first with two trailing zero bits. The first array axis is FEMM x and the second y. Fields are 630 little-endian half-precision magnitudes divided by 2 T after clipping. The stored .ans solutions retain all original precision. The archive includes six directly usable examples.

~~~bash
python3.12 -I -B -S experiments/seqto/exp9/fields9.py --restore --work thirteen --dest "$P/native"
python3.12 -B "$T/plot13.py" --work thirteen --out "$P/summary.png"
python3.12 -B "$T/examples13.py" --work thirteen --out "$P/edits.png"
~~~

## Fresh execution

Run the next command **only for a separate budget of 200 new FEMM analyses**. The wrapper ignores archived Experiment 13 outcomes in this mode. It regenerates the starting designs, measures the parents, locks the decisions, measures all distinct recommendations, allocates remaining discovery slots, and confirms the incumbent and top three. Charged incomplete calls stop the run. Do not automatically retry. Machine timing and any hashes that include timing will vary. A change in forces sufficient to reorder leaders can also change the adaptive batches.

~~~bash
python3.12 -I -B -S "$T/run13.py" --archive "$A" --kit "$K" --dest "$P/new" --run --workers 8
~~~

## Transfer

For another device, preserve the order of decisions and measurement, explicit abstentions, charging, matched comparisons and confirmation budget. Replace the geometry encoding, admissibility rules, material restriction, field grid, physical objective, mesh and historical exclusion set. Refit the local model and its deletion variants on the new data. Hold related designs together when assessing transfer. The patch orientation and regression hyperparameters in this study are specific to the C-core experiment.
