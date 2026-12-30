# Reproduce the C-core completion experiment

**Start here on a new machine.** The public repository holds the code, numerical targets, checksums and aggregate results. The owner keeps the two ZIP files separately. The offline kit alone is sufficient for the native run. The smaller archive independently records what the original run produced. Never publish either ZIP.

| Goal | Required input besides this repository | Entry point |
|---|---|---|
| Check the published comparison and regression tests | Python standard library | [Public checks](#public-checks) |
| Rebuild the tables from saved measurements | `SeqTO_New_Completions.zip`, 12,024,125 bytes | [Ledger replay](#ledger-replay) |
| Recreate the experiment, including fresh FEMM evaluations | `SeqTO_Offline_Kit.zip`, 270,799,410 bytes | [Native run](#native-run) |
| Apply the idea to another problem | An evaluator, a baseline, legal transitions and a predictor for that problem | [Worked example and transfer guide](transfer/README.md) |

The [method](method.md) defines the physics, action rules and estimand. The [protocol](protocol.md) was frozen before the new evaluations. **A successful reproduction reports four primary wins, five ties, zero losses and a failed five-win screen.** Do not count the separate fresh win as a fifth primary win.

The [verification record](verification.md) reports the clean-environment rerun and includes an optional check of all 474 new field records.

## Pin the source

| Record | Immutable revision |
|---|---|
| Decision rule before solving | [e5462275](https://github.com/arbi11/research_extender/blob/e5462275c26326be8b91453ed7007c22f0458b5d/experiments/seqto/completions/protocol.md) |
| Original results and experiment code | [5404f7cd](https://github.com/arbi11/research_extender/tree/5404f7cd0334e6100efcae0376d3b3c48ecc1a5c/experiments/seqto/completions) |
| Offline runner, tests and transfer example | [12e450a6](https://github.com/arbi11/research_extender/tree/12e450a67fbdd21ae1f6d1089fbb3d708bc405d5/experiments/seqto/completions) |

On a connected machine, get the pinned code in a new directory. Use a full Git checkout or preserve the directory structure `seqto-replay/experiments/seqto/` when copying that subtree. The runner uses the third parent of the completions directory as the checkout boundary. The runner imports files from its sibling directory `prospective`. The documentation you are reading was added after the runner commit. Keep this page for the commands.

```bash
git clone --no-checkout https://github.com/arbi11/research_extender.git seqto-replay
cd seqto-replay
git checkout --detach 12e450a67fbdd21ae1f6d1089fbb3d708bc405d5
git rev-parse HEAD
cd experiments/seqto/completions
```

All following commands start in that completions directory. The shell examples use Bash and CPython 3.12. Save the private ZIP(s) under a directory outside the checkout. Set `PRIVATE` in the environment that will run each command.

```bash
export PRIVATE="$HOME/seqto-private"
```

## Public checks

```bash
python3.12 -I -B -S check_results.py
python3.12 -I -B -S test_results.py -v
python3.12 -I -B -S test_portable.py -v
python3.12 -E -s -B -S transfer/test_paired.py -v
python3.12 -E -s -B -S transfer/example.py
```

These checks require no downloaded packages. They validate the seven published tables, rebuild the paired statistics and check the budget, excitation, diversity and confirmation records. Eleven regression tests cover altered tables and kit entries, occupied ports, plan changes, repeated requests, invalid scores and other failure cases. The example uses synthetic data. Its ordering of methods has no bearing on the C-core finding.

## Ledger replay

```bash
python3.12 -I -B -S check_results.py --archive "$PRIVATE/SeqTO_New_Completions.zip"
```

The archive SHA-256 is `b41e56a385c2f91d6482ff8df508e8082ea9efd310225373a51dd5e99ca6b1fd`. The verifier requires the original ZIP bytes and works on a temporary copy. It checks the locked plan hashes, regenerates six public tables, reconstructs all 450 selection records, and checks the saved confirmation table. No model inference or field simulation occurs in this mode.

## Native run

Use an isolated, network-disabled Linux x86-64 container with loopback enabled and a writable, executable private volume. The host supplies CPython 3.12 with `venv` and `ensurepip`, glibc, libstdc++ and libgcc. The reference environment used CPython 3.12.16 on Debian 13 with glibc 2.41. The included solver requires symbols up to GLIBC_2.38 and GLIBCXX_3.4.32. Use the reference platform when possible. Windows, macOS, ARM and other Python ABIs cannot run the bundled binaries directly.

Allow at least 2 GiB of free disk after copying the kit. Use more space to retain multiple runs. Choose 1–9 workers to suit memory. Six workers were used for the offline reconstruction. No GPU, Hugging Face session, service credentials, external model download or package index is needed. The launcher forces the included solver path and tests its loopback ports before starting FEMM. Keep ports 48906–48908, 49006–49008, 49030–49038 and 49066–49068 free.

The original ZIP SHA-256 is `2b75996d8416de0f786488d0b070ce76b0de80dddb9115d4cebfdace99745240`. Only use the trusted private kit and this pinned checkout. It includes executable software and serialized model checkpoints. The runner requires the exact 77 entries and compares each against [kit_files.json](kit_files.json) before installing wheels or loading any private module or model. The outer checksum identifies the distributed ZIP. A repacked ZIP can have different compression while still passing all member checks.

```bash
set -eu
umask 077
KIT="$PRIVATE/SeqTO_Offline_Kit.zip"
RUN="$PRIVATE/run-001"
python3.12 -I -B -S portable.py --kit "$KIT" --dest "$RUN" --workers 6
```

Use a **new, nonexistent** destination. The script refuses to merge runs or write within the source checkout. For a preliminary check, add `--preflight` and use a separate destination. This installs the offline environment and replays the 27 earlier streams from the three policies using their cached fields. A cache miss interrupts that check without starting FEMM. The preflight does not execute the solver binaries or produce new proposals.

### What the run actually rebuilds

1. Install 11 pinned wheels, including PyTorch 2.8.0+cpu and NumPy 2.3.5, in a new environment using only files from the kit. Recompute the 27 earlier PPO streams' first 200 requests each. All 5,400 requests must match in order. The old field values are inputs to this replay.
2. Start from the prior s2 caches. Generate three additional streams with seed 20261223. The expected physical work is 155 new executions for generation and 27 for missing prefix measurements. Reconstruct the first 195 distinct visits for each of the 30 cases.
3. Generate the candidates again with the frozen three-member model. Check 10,024 legal continuations and 90 five-item shortlists against the original movement rules. Before checking any proposed layouts, compare every paid prefix, model plan, selection and fresh PPO history to [native_reference.json](native_reference.json).
4. Lock the plans, verify the selected layouts and ordinary PPO tails, and audit all 120 arm budgets. The expected additional work is 292 native executions. Shared labels and previous caches account for the difference between 450 shortlist entries and 292 new executions.
5. Re-solve the 14 distinct final s2 PPO and direct designs in empty caches. Recompute the tables. The comparison requires identical verification records and identical public tables after removing only the search elapsed time column. The per-run plan digest also omits its elapsed time.

The experiment therefore performs **474 new evaluations and 14 independent repeats**. It starts where the earlier solver trial ended. It does not retrain the networks or regenerate the historical training corpus. The kit contains the frozen exclusion set of 241,835 masks, the three initial s2 caches and the 27 baseline histories. No completion outcomes or new-seed histories are needed as solver inputs. The comparison uses original hashes and published tables as targets.

### Inspect the output

```bash
python3.12 -E -s -B -S compare_native.py --work "$RUN/work"
python3.12 -E -s -B -S figure.py --work "$RUN/work" --out "$RUN/comparison.svg"
```

A successful run prints `All verified labels and seven result tables matched, excluding elapsed times.` The line `Screen passed: False` is the study decision, independent of the process exit status. The [results guide](method.md#how-to-read-the-evidence) explains the columns. Use the SVG to inspect both fresh comparisons. Its colors show iron in both layouts, iron unique to each and air. The reference SVG has SHA-256 `7a9a58ccbb7f0c6e6b0cbb02ef29be0b8bbaf9c2b44cff1843c31af919cc7a5d` with LF endings. Keep the figure private.

| Location inside RUN | Contents |
|---|---|
| `inputs/`, `venv/` | Validated kit files and isolated Python environment |
| `work/replayed/`, `work/fresh/` | Replayed earlier requests, new histories, field caches and solver logs |
| `work/first/`, `work/plans/`, `work/locks.json` | Paid prefixes, candidates, model scores, action suffixes, selected masks and original per-run hashes |
| `work/verify/`, `work/picks.csv` | Solver records, predictions and individual measurements. See prediction_errors.csv for aggregates. |
| `work/results/` | Seven regenerated tables |

### Diagnose a difference

| Symptom | First check |
|---|---|
| ZIP or file hash mismatch | Recover the original artifact. Keep the published hashes fixed. |
| Python or wheel failure | Use 64-bit CPython 3.12 with venv support on Linux x86-64. Check free space and executable mounts. |
| Solver fails to launch | Check the C/C++ runtimes, loopback and free ports. Use a clean isolated environment. Inspect the affected case's log. |
| Cached replay or prefix mismatch | Compare the first differing mask, excitation and field decoding. Check stream order, action masking and the first greedy play. |
| Plan mismatch | Compare the parent, action suffix, raw prediction and choice digests. CPU kernels may differ even with the same wheel versions. An unchanged choice does not establish identical predictions. |
| Confirmation or result mismatch | Preserve the run. Compare the raw forces, mesh, material, sign convention and cache provenance. Record the largest discrepancy before making any approximate comparison. |

For a new attempt use a new RUN directory. Never overwrite the original results or relax the comparison to manufacture a match. The [source reconstruction notes](source_inputs.md) cover rebuilding the private kit from the larger archives. For another device, use the [transfer guide](transfer/README.md) and a new protocol.
