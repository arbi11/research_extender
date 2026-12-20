# Reproduction record · 20 December 2026

The purpose of this run was to verify the [published C-core result](README.md) using the [offline procedure](reproduction.md). It reused the frozen policies and original pre-study caches. It is a repeatability check on the same host, with the same data and seeds. It adds no new statistical evidence to the original comparison.

## Environment and source

- Pinned runner [12e450a6](https://github.com/arbi11/research_extender/tree/12e450a67fbdd21ae1f6d1089fbb3d708bc405d5/experiments/seqto/completions), original result [5404f7cd](https://github.com/arbi11/research_extender/tree/5404f7cd0334e6100efcae0376d3b3c48ecc1a5c/experiments/seqto/completions).
- Debian 13, Linux x86-64, glibc 2.41, CPython 3.12.16. A fresh virtual environment installed all 11 wheels offline. PyTorch 2.8.0+cpu, NumPy 2.3.5 and one math thread per process. Six worker processes requested for the native rerun.
- Before running, the kit verified against all 77 expected files. A separate rebuild using the original inputs reproduced the distributed ZIP byte for byte. The hashes for both private archives are in the rerun guide.

## Recorded checks

| Check | Result |
|---|---|
| Clean GitHub copy | Fetched the pinned experiment directory and imported dependencies into a new folder. All 11 regression tests passed. |
| Ledger-only replay | All seven reference tables checked. Six recomputed from ledgers, one from the recorded confirmations. All 450 shortlist entries matched. |
| Controller replay | Same 5,400 ordinary requests in the same order across 27 previous streams. The three new streams also reproduced exactly. |
| Planning | 30 identical paid prefixes, 10,024 candidate paths and 90 shortlists. An additional three-worker run on the saved prefixes reproduced all plans and choices. |
| Solver | 155 generation, 27 prefix and 292 verification solves. The 474 fresh field records matched the original fingerprint below. |
| Empty-cache validation | All 14 distinct s2 final designs reproduced their recorded force exactly. |
| Endpoints | Every paired force and all seven result tables matched after excluding elapsed search time. The primary mean remained +0.32124272%, with four wins and five ties. |
| Design comparison | Regenerated SVG matched byte for byte. Rendering with the original Inkscape installation also reproduced the PNG. |

The primary comparison still misses its predeclared win threshold. Do not pool this reproduction with the original trial.

## Optional field-level verification

The standard runner checks the plans, measured forces and result tables. The following extra check also covers the saved field values of all 474 new solver records. Use the same Bash variables as the [native run](reproduction.md#native-run). Each original solver cache was append-only. The per-file counts identify the new records at the end. Sorting removes differences in worker scheduling. Timestamps, process memory and solve durations are deliberately excluded.

```bash
python3.12 -I -B -S - "$RUN/work" <<'PY'
import csv, hashlib, json, pathlib, sys
from collections import Counter
root = pathlib.Path(sys.argv[1])
totals = Counter()
with (root / 'results' / 'accounting.csv').open() as f:
    for row in csv.DictReader(f):
        stem = row['designer'] + '_' + row['at'] + '.jsonl'
        if row['designer'] == 's2':
            totals['fresh/' + stem] += int(row['new_rollout']) + int(row['new_prefix'])
        totals['verify/' + stem] += int(row['new_ppo_tail']) + int(row['new_completions'])
records = []
for path, n in sorted(totals.items()):
    with (root / path).open() as f:
        rows = [json.loads(line) for line in f]
    if n:
        for r in rows[-n:]:
            records.append([path, r['key'], r['iron'], r['force_N'], r['mean_b'], r['flux16']])
encoded = json.dumps(sorted(records), separators=(',', ':'), allow_nan=False).encode()
print(len(records), hashlib.sha256(encoded).hexdigest())
PY
```

The original, the reduced private ledger and the clean native rerun produced the same line.

```text
474 09f1de66883e2da93d6aaa0a146a605b3fb360ff59c895cbfd6c6e9a4dd9deb1
```

A different hash is a signal to compare the first differing record. Preserve both sets of outputs. A changed bit in a field, a different append order across the input boundary, or a new numerical backend may affect the fingerprint. This test makes no claim about agreement with physical measurements or a different mesh.
