"""Validate a completed AIS6002 run and, when available, compare its saved metrics."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parent
SEEDS = [11, 23, 37]
STAGES = {"E": 15, "E-followup/base": 33, "E-followup/reflow": 27}
TIMING = {"milliseconds", "timing_trials_ms", "train_seconds", "teacher_seconds"}
ATOL, RTOL = 1e-6, 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, field):
    """Check every non-timing field, including individual seeds, curves and mode counts."""
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"Fields differ at {field}")
        for key, value in expected.items():
            if key not in TIMING and key != "environment":
                compare(actual[key], value, f"{field}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"Length mismatch at {field}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{field}[{i}]")
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL),
                f"{field}: got {actual}, expected {expected}")
    else:
        require(actual == expected, f"{field}: got {actual}, expected {expected}")


def check_records(data, stage):
    rows = data["rows"]
    require(data["config"]["seeds"] == SEEDS, f"Wrong seeds in {stage}")
    require(len(rows) == STAGES[stage], f"Wrong row count in {stage}")
    for seed in SEEDS:
        group = [row for row in rows if row["seed"] == seed]
        settings = {(r.get("model"), r.get("method"), r.get("solver"), r["nfe"]) for r in group}
        require(len(settings) == STAGES[stage] // 3, f"Missing setting for {stage}, seed {seed}")
    for row in rows:
        frequencies = np.array(row["mode_frequencies"])
        require(len(frequencies) == 8 and np.all(frequencies >= 0), "Invalid mode frequencies")
        compare(float(frequencies.sum()), 1.0, "frequency sum")
        compare(row["mode_tv"], float(abs(frequencies - 1 / 8).sum() / 2), "mode TV")
        require(0 <= row["within_two_sigma"] <= 1, "Invalid near-center rate")
        if row["nfe"] is not None:
            trials = row["timing_trials_ms"]
            require(len(trials) == (3 if row["nfe"] == 512 else 5) and min(trials) > 0, "Bad timings")
            compare(row["milliseconds"], median(trials), "median timing")


def check_outputs(root, base):
    for row in base["decomposition"]:
        total = row["oracle_pair_mse"] + row["field_mse"] + row["cross_term"]
        compare(row["pair_mse"], total, "velocity loss identity")
    with np.load(root / "E-followup/base/trajectories.npz", allow_pickle=False) as traces:
        np.testing.assert_allclose(traces["time"], np.linspace(0, 1, 9))
        for seed in SEEDS:
            ref = traces[f"{seed}_rk4"]
            require(ref.shape == (9, 2048, 2) and np.isfinite(ref).all(), "Invalid RK4 path")
            record = next(r for r in base["trajectory_errors"] if r["seed"] == seed)
            for name in ("euler8", "euler32"):
                path = traces[f"{seed}_{name}"]
                require(path.shape == ref.shape and np.isfinite(path).all(), "Invalid Euler path")
                np.testing.assert_array_equal(path[0], ref[0])
                rmse = np.sqrt(((path - ref)**2).sum(axis=-1).mean(axis=1))
                np.testing.assert_allclose(rmse, record[name], atol=ATOL, rtol=RTOL)
    for seed in SEEDS:
        for name in ("E/velocity", "E-followup/reflow/shuffle", "E-followup/reflow/reflow"):
            state = torch.load(root / f"{name}_{seed}.pt", weights_only=True, map_location="cpu")
            shapes = [(96, 3), (96,), (96, 96), (96,), (2, 96), (2,)]
            require([tuple(v.shape) for v in state.values()] == shapes, f"Invalid layers in {name}")
            require(all(torch.isfinite(v).all() for v in state.values()), f"Invalid weights in {name}")
    for name in ("E/transport", "E-followup/base/e1_trajectory", "E-followup/base/e2_budget",
                 "E-followup/base/e3_error", "E-followup/base/e4_velocity", "E-followup/reflow/e5_reflow_paths"):
        with Image.open(root / f"{name}.png") as image:
            image.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Metrics tree with E/, E-followup/ and E-direction/ subfolders")
    args = parser.parse_args()
    root = ROOT / "runs"
    ref = args.reference or ROOT / "reference"
    has_ref = args.reference is not None or ref.is_dir()
    if has_ref:
        require(root.resolve() != ref.resolve(), "Use an independent reference directory")
    results = {}
    for stage, count in STAGES.items():
        path = Path(stage) / "metrics.json"
        data = json.loads((root / path).read_text(encoding="utf-8"))
        json.dumps(data, allow_nan=False)
        check_records(data, stage)
        if has_ref:
            expected = json.loads((ref / path).read_text(encoding="utf-8"))
            compare(data, expected, stage)
        results[stage] = data
        print(stage, count, "records checked")
    base = results["E-followup/base"]
    check_outputs(root, base)
    direction = json.loads((root / "E-direction/metrics.json").read_text(encoding="utf-8"))
    json.dumps(direction, allow_nan=False)
    if has_ref:
        saved = json.loads((ref / "E-direction/metrics.json").read_text(encoding="utf-8"))
        compare(direction, saved, "E-direction")
    with Image.open(root / "E-direction/e_direction.png") as fig:
        fig.verify()
    subprocess.run([sys.executable, "-B", str(ROOT / "experiments/check_direction.py")], check=True)
    print("Environment:", base["environment"])
    print("9 checkpoints, 7 figures, 9 base path arrays and 132 perturbation records checked")
    for solver in ("Euler", "Heun"):
        rows = [r for r in base["rows"] if r["solver"] == solver and r["nfe"] == 32]
        print(solver, "at 32 NFE: mean RMSE = %.5f" % mean(r["endpoint_rmse"] for r in rows))
    print("PASS: reference comparison and internal checks" if has_ref else
          "PASS: internal checks only (no reference folder)")


if __name__ == "__main__":
    main()
