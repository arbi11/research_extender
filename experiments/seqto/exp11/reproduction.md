# Reproduce Experiment 11 without a solver

The private SeqTO_Experiment11.zip includes all required data, split definitions, 15 trained encoders, scores, decisions and the portable signed model. The public branch holds the code, protocols and aggregate tables. Keep the extracted archive outside the repository. No script here needs a network, GPU, Hugging Face access or new FEMM calls.

## Quick start with Python and NumPy

Extract into a fresh private directory. All paths below are relative to the extracted root.

~~~bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c SHA256SUMS
T=experiments/seqto/exp11
D=data
P=pilot
python3.12 -B "$T/recommend.py" --model "$P/deploy/policy.json" --request "$P/deploy/example.json" > ranking.json
python3.12 -c "import json; print(json.load(open('ranking.json'))['stay'])"
~~~

The example should return True and rank 188 archived challengers. For new choices, use JSON with these fields.

- **source** is the original 158-character lowercase hexadecimal key for an 18 × 35 occupancy grid, row-major and most significant bit first with two trailing zero bits.
- **flux16** is the source solver's existing Base64 string. Decode as 630 little-endian half-precision values of clipped field magnitude divided by 2 T, in the same row-major order. The Python score function accepts the decoded field magnitude in tesla.
- **candidates** is a list of unique keys, each relocating one iron cell. Validate original controller construction paths separately. The scorer checks occupancy, window, iron count and relocation. It cannot certify the paint order.

Only the source field is needed. Higher scores favor a move, and no positive score means stay. Scores are uncalibrated estimates in newtons. Always validate a selected layout in FEMM before accepting a record. This checkpoint uses the 523 training masks from the archive stress test. Each of the five held-out families had a separate fit.

## Independent checks

These commands use NumPy and the standard library. The audit script for the four primary metrics uses the standard library alone.

~~~bash
python3.12 -B "$T/audit11.py" --data "$D" --scores "$P/scores" --out audit.csv
python3.12 -B "$T/replicate11.py" --data "$D" --detail "$P/context.csv" --summary "$T/results/direction.csv"
python3.12 -B "$T/stress_audit.py" --data "$D" --detail "$P/stress.csv" --results "$T/results"
(cd "$P" && sha256sum -c "../$T/scores.sha256")
~~~

## Rebuild every model and report

Use Linux x86-64, CPython 3.12, venv and the original private SeqTO_Offline_Kit.zip in the parent directory. The environment script extracts and verifies the 11 offline wheels. If using your own environment, the CPU training run used NumPy 2.3.5 and PyTorch 2.8.0+cpu. Matplotlib is needed only for the optional chart.

~~~bash
TMPDIR11=$(mktemp -d)
python3.12 -I -B -S "$T/environment.py" --kit ../SeqTO_Offline_Kit.zip --out "$TMPDIR11/env"
PY="$TMPDIR11/env/venv/bin/python"
"$PY" -I -B -S "$T/reproduce.py" --data "$D" --out "$TMPDIR11/new" --workers 2
"$PY" -E -s -B "$T/stress_audit.py" --data "$D" --detail "$TMPDIR11/new/stress.csv" --results "$TMPDIR11/new/results"
"$PY" -E -s -B "$T/export.py" --data "$D" --paths "$TMPDIR11/new/stress.csv" --out "$TMPDIR11/export"
cmp "$P/deploy/policy.json" "$TMPDIR11/export/policy.json"
python3.12 -B "$T/figure11.py" --results "$T/results" --out "$TMPDIR11/experiment11.png"
~~~

Use a new output directory on every run. Add --fits "$P/fits" to reproduce.py to reuse trusted JEPA checkpoints. The runner sets BLAS and Torch threading, runs the derivative tests, rebuilds folds, scores three quadrature orders and compares ten tables byte for byte. It reports differences instead of overwriting published measurements. Small numerical changes across machines can change choices near ties. Inspect results/ties.csv and compare the winners with a 1e−10 score tolerance before drawing conclusions.

## Input provenance

Inputs were copied from SeqTO_Experiment10.zip and the original offline kit. The starts, wave1, wave2, nine and wave pool CSVs come from pilot/data. The file ten.csv is study/paired.csv. The reference comes from prior/native3/1/cache.jsonl and challengers.csv is pilot/data/exp7.csv. The three cache CSVs were deduplicated by cache_data.py from the offline kit's seed and trial ledgers, verifying exact force and field agreement. The manifests inputs.json and stress_inputs.json pin these files. The code also uses the shared geometry/designs.py, learn.py and rank.py from the previous pilot. Their exact versions and the kit manifest are included in the private package.
