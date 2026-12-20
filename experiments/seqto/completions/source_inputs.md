# Rebuild the private offline kit from the original inputs

This is the recovery path for the owner of the larger source archives. For ordinary use follow the [one-command native run](reproduction.md#native-run). The kit starts with three frozen PPO policies, a three-member force ensemble, the earlier trial and solver caches. It contains the files used for inference. Rebuilding the trained weights would be a separate study.

## Inputs and boundaries

Use a trusted, private Linux environment separate from the checkout. Match the [main source hashes](../prospective/checksums.json), [secondary source hashes](../prospective/secondary_checksums.json) and [77 kit hashes](kit_files.json). Keep every original input read-only. Only the scratch directory and output file need to be writable.

| Bash variable | Required contents |
|---|---|
| `BOOK` | Extracted book root with C5, the bundled Python FEMM wrapper, license, base model and Linux x86-64 solver files. Include the transitive import `C5/thesis_redo/c5_stageA.py` as well as the Stage B and PPO modules. |
| `ARCHIVE` | The reduced replication package's `inputs` folder, as in the [preceding study](../prospective/reproduction.md). |
| `ASSETS` | Original policies, prediction code, old and rebuilt models, seed caches, search and beam records and the two compressed source snapshots. These are the files enumerated by the main and secondary source manifests. |
| `TRIAL` | The reduced `trial` directory extracted from the earlier solver trial or the `completions/trial` directory from the verified ledger archive. These contain identical copies of the 37 files used by the kit. |
| `WHEELS` | Directory containing exactly the eleven Python wheels listed in the kit manifest. |
| `BUILD` | A new private scratch directory outside the checkout. Use absolute paths for all six variables. |

The source reconstruction requires the zstd executable. The complete offline kit itself has no zstd dependency. Use the CPU Python environment described in the [rerun guide](reproduction.md), with the solver directory from this book. The wrapper and model loader execute private code. Use trusted originals only.

## Recover the Python wheels if needed

Use CPython 3.12 on Linux x86-64. If the original wheels are unavailable locally, the following commands request the same versions on a connected build machine. Repository hashes determine whether the retrieved files are actually interchangeable. Do not silently substitute a different binary.

```bash
set -eu
mkdir -p "$WHEELS"
python3.12 -m pip download --no-deps --only-binary=:all: --dest "$WHEELS" \
  --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python3.12 -m pip download --no-deps --only-binary=:all: --dest "$WHEELS" \
  numpy==2.3.5 typing_extensions==4.16.0 sympy==1.14.0 mpmath==1.3.0 \
  filelock==4.7.0 fsspec==2026.9.0 jinja2==3.1.6 markupsafe==3.0.4 \
  networkx==3.7 setuptools==84.2.1
```

## Recreate the exclusion list, seed caches and kit

From the completions directory, run the following with the trusted original Python environment active. Preparation uses only the earlier recorded streams. Do this before running any fresh solver calls. Never feed the output of the later verification stage back as the starting cache.

```bash
set -eu
umask 077
mkdir "$BUILD"
export FEMM_DIR="$BOOK/_toolchain/femm-qt/linux-x86_64"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
base=(--book "$BOOK" --archive "$ARCHIVE" --assets "$ASSETS")
prior=("${base[@]}" --trial "$TRIAL" --work "$BUILD" --workers 3)
python -E -s -B seed_cache.py "${prior[@]}"
python -E -s -B prepare.py "${prior[@]}" --phase previous
python -E -B -S make_kit.py "${base[@]}" --trial "$TRIAL" \
  --seed "$BUILD/fresh" --historic "$BUILD/historic.txt" --wheels "$WHEELS" \
  --out "$BUILD/SeqTO_Offline_Kit.zip"
```

Expected cache sizes are 7,160 layouts at 375 AT, 6,692 at 500 AT and 6,419 at 625 AT. The exclusion list has 241,835 different masks. It includes the older s2 archives at every excitation. Its SHA-256 is `cb1bc63c9680dd17b5b9ba794fc8d0553a1dfcffa24fe6063167442f1c738af9`.

[make_kit.py](make_kit.py) selects only the listed inputs, removes timing and resource metadata from the seed caches, sorts them by key and checks every resulting file against the committed manifest. Leave the full source snapshots out of the kit. If a check fails, discard the partial new ZIP after diagnosis. The [native runner](portable.py) independently checks all filenames, the total size limit and each file hash before use.
