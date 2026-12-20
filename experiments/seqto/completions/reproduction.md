# Reproduce the completion experiment

## Public arithmetic check

From this directory, run `python -S report.py` with Python 3.12. It uses only the standard library. It checks the 30 paired records, recomputes the incumbent and mean percentage changes, and applies the [decision rule](protocol.md). An original policy's score is the best force among its 200 distinct requests. Each completion arm shares the first 195 and then pays for five new masks.

## Private rerun

Use the same trusted Linux environment, software, hardware inputs and weights as the [preceding trial](../prospective/reproduction.md), including the optional rebuilt ensemble, both original training snapshots and zstd. The manifest files in that directory pin the original and rebuilt artifacts. Set BOOK, ARCHIVE and ASSETS as described there. TRIAL points to the extracted private trial with the earlier 27 histories, the corresponding per-case FEMM caches and scores.json. WORK must be a new private directory outside the repository. The executable scripts rely on Linux worker processes. Keep simulator ports free, including 48906–48908, 49006–49008, 49030–49038 and 49066–49068.

The fresh generation cache can be initialized from the full s2 solver caches left by the preceding trial or from the smaller exported caches plus matching original seed and search solves. Initializing with only the smaller trial export will require more new executions for previously seen states. Costs per arm always include those requests. Native solve counts in the report describe the original execution with the full prior caches.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$WORK/fresh" "$WORK/results"
base=(--book "$BOOK" --assets "$ASSETS" --archive "$ARCHIVE")
run=("${base[@]}" --trial "$TRIAL" --work "$WORK" --workers 4)
python seed_cache.py "${run[@]}"
python fresh.py "${base[@]}" --work "$WORK/fresh" --port 48900
python prepare.py "${run[@]}"
python plan.py "${run[@]}"
python audit_paths.py "${run[@]}"
python verify.py "${run[@]}" --workers 6 --port 49030
python confirm.py "${run[@]}" --workers 2
python report.py --work "$WORK" --out "$WORK/results"
python account.py --work "$WORK" --trial "$TRIAL" --out "$WORK/results/accounting.csv"
python -S diversity.py --work "$WORK" --out "$WORK/results/diversity.csv"
cp "$WORK/confirmation.csv" "$WORK/results/confirmation.csv"
python -S report.py --out "$WORK/results"
```

The previous and fresh phases of prepare.py and plan.py support separate runs with `--phase previous` and `--phase fresh` after preparing the shared historical exclusion set. The fresh procedure reuses the earlier generator with its full-layout counter set to 200. This makes its cost identical to ordinary PPO request order. Each play can stop on reaching 180 iron cells because legal moves cannot add more material there.

The proposal algorithm receives only the first 195 masks, measured forces and head states, the historical mask exclusion set and the frozen predictor. That set excludes every exact geometry in the source archives, including the held-out designer's older archives, at any excitation. It never uses the later decisions in the 30 runs for filtering. The private audit replays each suffix against the original controller and verifies the action horizon, rank order, local correction and seeded random control. Each proposal is a full 180-cell layout.

Full reproduction needs the trusted book kit. To recompute the main scores from already verified private outputs without the simulator, run `python -S report.py --work "$WORK" --out "$WORK/results"`. The selection hashes are checked before reading outcomes. A private picks.csv is generated in WORK. Only aggregate prediction errors are published.

## Reading the post-hoc checks

In diversity.csv, earlier repeats count direct choices that already appeared on an earlier s2 stream at the same excitation, in ascending stream order. Distinct counts accumulate in that order. Cell changes count all positions that differ between two masks. Moving one iron cell to an empty position changes two positions. The minimum and maximum compare pairs within each five-item shortlist. The comparison to PPO uses the strongest of the five proposals before retaining the incumbent. The last column checks a winning mask against all 27 earlier PPO runs at any excitation, each limited to 200 paid requests. Non-wins leave that column blank.

The hashes in locks.json protect the original plans during scoring. A fresh rerun will produce different file hashes because each plan also stores elapsed time. Compare the selected masks, solver forces and summary tables for the same inputs. For timing comparisons, use the same machine and worker count.
