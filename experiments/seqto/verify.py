"""Check published tables without private data, or compare a fresh run to them."""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-7)
    except (ValueError, TypeError):
        return False


def compare_tables(folder, subset=RESULTS):
    count = 0
    for ref in sorted(subset.rglob("*.csv")):
        path = ref.relative_to(RESULTS)
        with (folder / path).open(encoding="utf-8", newline="") as stream:
            actual = list(csv.DictReader(stream))
        expected = rows(path)
        check(len(actual) == len(expected) > 0, f"Unexpected row count in {path}")
        for i, (left, right) in enumerate(zip(actual, expected), 2):
            check(left.keys() == right.keys(), f"Column mismatch in {path}")
            for field, val in left.items():
                check(close(val, right[field]), f"Mismatch at {path}, row {i}, {field}")
        count += 1
    for ref in subset.rglob("*.json"):
        path = ref.relative_to(RESULTS)
        check(json.loads(ref.read_text()) == json.loads((folder / path).read_text()), str(path))
    return count


def check_models(detail, summary, metrics, seeds):
    fits = [r for r in rows(detail) if int(r["seed"]) >= 0]
    models = {r["arm"] for r in fits}
    check(len(models) == 5, f"Expected five arms in {detail}")
    for model in models:
        part = [r for r in fits if r["arm"] == model]
        pairs = {(int(r["designer"]), int(r["seed"])) for r in part}
        expected = {(i, seed) for i in range(3) for seed in seeds}
        check(len(part) == 9 and pairs == expected, f"Missing or duplicate fits for {model}")
        totals = [r for r in rows(summary) if r["arm"] == model]
        check(len(totals) == 1, f"Expected one summary for {model}")
        for metric in metrics:
            value = statistics.mean(float(r[metric]) for r in part)
            check(close(totals[0][metric], value), f"Mismatch for {model} {metric}")
    return len(fits)


def check_public():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "group_sensitivity.py")],
                       cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        check(compare_tables(Path(tmp), RESULTS / "sensitivity") == 5, "Controller tables")
    total = check_models("field_probe/fold_seed.csv", "field_probe/macro_means.csv",
                         ("medape_pct", "elite_medape_pct", "equal_iron_acc_pct"), (41, 42, 43))
    total += check_models("transition/seed_metrics.csv", "transition/summary.csv",
                          ("medape_pct", "hard_loss_pct", "hard_top1_pct"), (17, 29, 53))
    for method, wins in (("ema_jepa", 0), ("residual_jepa", 9)):
        part = [r for r in rows("transition/seed_metrics.csv") if r["arm"] == method]
        count = sum(float(r["latent_mse"]) < float(r["copy_mse"]) for r in part)
        check(count == wins, f"Copy baseline for {method}")
    shortlist = rows("calibration/shortlists.csv")
    for method, expected in (("frozen", 4), ("residual_spatial", 8)):
        group = [r for r in shortlist if r["method"] == method and r["k"] == "5"]
        check(len({(r["designer"], r["at"]) for r in group}) == len(group) == 9, method)
        check(sum(float(r["shortfall_pct"]) <= 1 for r in group) == expected, method)
    replay = [r for r in rows("branch/replay_summary.csv")
              if (r["k"], r["min_support"], r["group"]) == ("2", "4", "all")]
    check(len(replay) == 1 and replay[0]["states"] == "40" and replay[0]["cases"] == "13",
          "Replay coverage")
    print(f"Verified 5 regenerated controller tables, summaries for {total} fits, "
          "copy baselines, shortlist counts and replay coverage.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="Run directory produced by run_all.py")
    args = parser.parse_args()
    check_public()
    if args.compare:
        check(args.compare.resolve() != RESULTS, "Pass the local rerun directory.")
        count = compare_tables(args.compare)
        check(count == 19, "Unexpected number of result tables")
        print(f"All {count} CSVs and data checks match the reference within tolerance.")


if __name__ == "__main__":
    main()
