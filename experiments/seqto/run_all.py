"""Recompute all five studies in a separate local directory with the private inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDIES = ("group_sensitivity", "branch_replay", "calibration", "transition_jepa", "field_probe")


def required_files():
    for i in range(3):
        yield f"s{i}/plays.jsonl"
        yield f"s{i}/results_exp2_s{i}.json"
        yield f"control_s{i}/decisions.jsonl"
        yield f"control_s{i}/new_solves_control.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Extracted inputs directory")
    parser.add_argument("--out", type=Path, default=ROOT / "runs",
                        help="Directory for local outputs, including private trajectories")
    args = parser.parse_args()
    data = args.data_root.expanduser().resolve()
    output = args.out.expanduser().resolve()
    missing = [p for p in required_files() if not (data / p).is_file()]
    if missing:
        parser.error("Expected private files under the inputs directory. Missing " + ", ".join(missing))
    if output == data or output.is_relative_to(data) or output == ROOT or output.is_relative_to(ROOT / "results"):
        parser.error("Choose a separate output directory outside the inputs and published results.")
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)  # Validation uses assertions in the study scripts.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    for study in STUDIES:
        cmd = [sys.executable, str(ROOT / (study + ".py"))]
        if study != "group_sensitivity":
            cmd.append(str(data))
        print(f"Running {study}", flush=True)
        subprocess.run(cmd, cwd=output, env=env, check=True)
    print(f"Completed all studies in {output}")


if __name__ == "__main__":
    main()
