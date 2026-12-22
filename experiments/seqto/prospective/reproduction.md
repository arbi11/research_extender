# Reproducing the trial

## Public checks

With Python 3.12, run `python -I -S report.py` in this directory after the tables are available. It checks the force controls, cost identities, prefix invariants and all 81 main rows and rebuilds the summary, designer, case and coverage tables in memory. This arithmetic audit does not regenerate private trajectories. The five synthetic accounting tests in `python test_trial.py` use the parent directory's [requirements](../requirements.txt).

## Full private rerun

The simulator requires the trusted original Linux x86-64 FEMM 5 cloud kit with its Qt libraries, the unchanged SeqTO-v3 Python environment and trained checkpoints. This trial used Python 3.12, the [parent dependencies](../requirements.txt) and PyTorch 2.8.0+cpu. The private Experiment 2 runner loads trusted model files. Check their hashes before loading. Use the [main checksums](checksums.json) for the exact filenames and versions. Do not substitute mock solves.

Set four absolute paths. Keep all private directories outside the Git checkout.

- `BOOK` points to the extracted book root with `C5`, `vendor` and `_toolchain`.
- `ARCHIVE` points to the reduced replication package's `inputs` directory.
- `ASSETS` contains s0.pt through s2.pt (selected policies), the original exp2_what_if.py and its guesser directory, plus cache_0.jsonl through cache_2.jsonl (original seed caches) and exp2_0.jsonl through exp2_2.jsonl (search solves).
- `WORK` points to a fresh directory. Use an empty directory even when repeating the trial. The generator skips completed records to support resuming an interrupted run with identical inputs.

Set a free local port range for the workers if required. The default starts at 48760, with validation starting at 48790. One worker runs one solver. Set `--workers` to suit available memory. The recorded run used seven workers and restarted FEMM every five new solves. The solver is called through the kit's own Python interface. The reward divisor is one because the frozen policy consumes observations only.

Run in Bash from this directory. The second prepared cache stays untouched to audit the exact records added during the experiment. Write regenerated summaries to a separate destination.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
common=(--book "$BOOK" --assets "$ASSETS" --archive "$ARCHIVE" --work "$WORK" --workers 7)
python prepare.py "${common[@]}"
mkdir "$WORK/initial" "$WORK/results"
cp "$WORK"/s?_???.jsonl "$WORK/initial/"
python validate_solver.py "${common[@]}"
python generate.py "${common[@]}"
python judge.py "${common[@]}"
python report.py --work "$WORK" --out "$WORK/results"
python audit.py --work "$WORK" --initial "$WORK/initial" --archive "$ARCHIVE" --out "$WORK/results/accounting.csv"
python replay_archive.py "$ARCHIVE" --out "$WORK/results/archive.csv"
python -I -S report.py --out "$WORK/results"
```

The generator terminates a play as soon as its geometry reaches 180 cells. It saves the ordered first visits, action prefixes and greedy checks privately. The judge rebuilds all visited masks from the moves and locks all shortlist choices before requesting the remaining force labels. Shared physical computation is an optimization. The logical charge for each arm includes its own paid masks, even when another arm, stream or historical simulation already paid for them.

## Optional rebuilt ensemble

This [secondary analysis](secondary.md) uses the three rebuilt members under `ASSETS/rebuilt`, the beam-search solves and the two original training snapshots listed in [secondary checksums](secondary_checksums.json). It also requires the zstd command. All original artifacts remain private. The source audit streams through the old archives to find exact mask matches.

```bash
python sources.py --assets "$ASSETS" --archive "$ARCHIVE" --work "$WORK"
python rebuilt.py --assets "$ASSETS" --book "$BOOK" --work "$WORK" --out "$WORK/results"
```

A rerun on different BLAS, PyTorch or solver builds can diverge at close policy logits. Compare the greedy checks and paired scores before drawing conclusions. Raw action sequences, full force ledgers, fields and model files are deliberately excluded from Git.
