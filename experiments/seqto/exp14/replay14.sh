#!/usr/bin/env bash
# Run from an extracted private Experiment 14 archive. No magnetic analyses.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
if [[ $# -ne 2 || ! -f "$1" || -e "$2" ]]; then
    echo 'Usage: bash experiments/seqto/exp14/replay14.sh KIT_ZIP NEW_DIRECTORY' >&2
    exit 2
fi
kit=$(realpath "$1")
echo "2b75996d8416de0f786488d0b070ce76b0de80dddb9115d4cebfdace99745240  $kit" | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
mkdir -p "$2"
p=$(realpath "$2")
t=experiments/seqto/exp14
python3.12 -m zipfile -e "$kit" "$p/inputs"
chmod u+x "$p"/inputs/book/_toolchain/femm-qt/linux-x86_64/{femm_headless,fkn}
python3.12 -m venv "$p/venv"
py="$p/venv/bin/python"
"$py" -m pip install --no-index --no-deps "$p"/inputs/wheels/numpy-*.whl
"$py" "$t/test14.py"
"$py" "$t/run14.py" --base . --inputs "$p/inputs" --work fourteen --audit
mkdir "$p/results"
"$py" "$t/verify14.py" --base . --inputs "$p/inputs" --work fourteen --out "$p/results/calls.csv"
cp fourteen/{predictions.csv,stage*_lock.json} "$p/results/"
"$py" "$t/report14.py" --folder "$p/results" --save
"$py" "$t/flux14.py" --inputs "$p/inputs" --work fourteen --out "$p/fields" --workers 6
diff -qr fourteen/flux "$p/fields"
"$py" "$t/diagnostics14.py" --base . --work fourteen --folder "$p/results" --export
diff -qr "$t/results" "$p/results"
echo 'Verified every result table and all 200 fields. No new magnetic analyses.'
