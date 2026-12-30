# Reproduce the 625 AT diversity comparison

Use the `feature/seqto-codex-experiments` branch of [research_extender](https://github.com/arbi11/research_extender/tree/feature/seqto-codex-experiments/experiments/seqto/diversity625). Preserve the checkout structure, including the sibling completions and prospective folders. Run the following in Bash from `experiments/seqto/diversity625`. The [pre-measurement commit](https://github.com/arbi11/research_extender/commit/432bb775a96819864bb1e34de631355f7de70e7d) pins the core scripts and selection digests. Use the subsequent results commit for the published tables and diagnostic scripts.

## Public checks

```bash
python3.12 -E -s -B -S test_audit.py -v
python3.12 -E -s -B -S assessment.py
```

The four tests cover geometry decoding, greedy selection including fallback, prediction ties, previous selections and accounting. The second command recomputes the paired comparisons from runs.csv. A successful check reports `Advance diversity: False`. This is the scientific decision. It is distinct from a failed integrity check.

## Replay the measurement ledger

The private archive `SeqTO_625AT_Diversity.zip` has SHA-256 `7467e86598dbefb05f614f90a52c4e783bbd535eff41df8cb84f9f437b1716d4`. Set PRIVATE to the directory containing the saved ZIP. Use a private working directory with no existing results. Keep the geometry files and field records outside Git.

```bash
set -eu
umask 077
PRIVATE="$HOME/seqto-private"
FILE="$PRIVATE/SeqTO_625AT_Diversity.zip"
echo "7467e86598dbefb05f614f90a52c4e783bbd535eff41df8cb84f9f437b1716d4  $FILE" | sha256sum -c -
TMP=$(mktemp -d)
python3.12 -m zipfile -e "$FILE" "$TMP"
WORK="$TMP/study"
(cd "$WORK" && sha256sum -c SHA256SUMS)
python3.12 -E -s -B -S assessment.py --work "$WORK" --out "$WORK/check"
for f in "$WORK"/check/*.csv
do
  cmp "$f" "results/$(basename "$f")"
done
(cd "$WORK" && sha256sum -c SHA256SUMS)
python3.12 -E -s -B -S spacing.py --work "$WORK" --out "$WORK/spacing.svg"
```

This validates the locked plans, independently reconstructs the selection from occupied cells, reconciles the ledger and the confirmations, and regenerates the five result tables plus the private picks.csv. The second integrity check verifies the regenerated picks. The diagnostic route counts require the original movement code in the offline kit.

## Full native rerun

Use the [same isolated environment and two private inputs](../completions/reproduction.md#native-run) as the C-core trial. Use the Linux x86-64 runtime with CPython 3.12 and venv, no external network, loopback enabled and at least 3 GiB free. Leave localhost ports 49108–49115, 49208–49215 and 49308–49315 free. The original execution used eight workers. Reduce the worker count on smaller machines. The model loader requires trusted inputs. The runner checks the offline kit member hashes and the prior archive hash before loading models.

```bash
set -eu
PRIVATE="$HOME/seqto-private"
RUN="$PRIVATE/diversity-run-001"
python3.12 -I -B -S run.py --kit "$PRIVATE/SeqTO_Offline_Kit.zip" \
  --archive "$PRIVATE/SeqTO_New_Completions.zip" --dest "$RUN" --workers 8
```

Choose a new destination for each attempt. The offline kit supplies the 6,419 initial s2 fields at 625 AT, hardware model, frozen checkpoints, original policy references, exclusion list and Python wheels. The earlier ledger supplements the starting cache to 6,523 distinct fields and supplies the four comparison histories. Each new stream starts from this same cache independently. The planner reads just the first 195 requests, fixed exclusions and predictor. All cases keep their original direct and random controls.

The workflow is [rollout](rollout.py), [selection](choose.py), [independent audit](audit.py), [measurement and independent solves](measure.py), then [assessment](assessment.py). The full command checks the [pinned input, candidate and choice digests](reference.json) before evaluating new proposals. Plan fingerprints omit the elapsed time only. A different CPU may change the low bits of predicted scores. Inspect the paid, plan and choices digests separately. Preserve a divergent run and investigate before treating it as a replication. The recorded run used the scripts in these stages. The assembled wrapper is provided for the next machine.

### Additional diagnostics

```bash
args=(--run "$RUN" --old "$RUN/old/completions")
"$RUN/venv/bin/python" -E -s -B diagnose.py "${args[@]}"
cmp "$RUN/study/results/diagnostics.csv" diagnostics.csv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$RUN/venv/bin/python" -E -s -B recheck_model.py "${args[@]}"
```

Run these once after a full reconstruction. The first diagnostic tests whether a legal route to the earlier record appears before a candidate actually retained from the same parent. Every positive witness is replayed through the original controller. A blank route count means the prefix already contained the record. The second diagnostic prints the old stream, candidate count, maximum absolute score difference in newtons and three agreement flags for paths, prior picks and diversity picks. Neither changes the primary result. Both use zero new field solves.
