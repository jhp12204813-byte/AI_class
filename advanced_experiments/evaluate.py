"""Repeat the paired confirmation in memory. Never write into the submission."""
import argparse
import csv
import hashlib
import math
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import tinytrack as tt

ROOT = Path(__file__).resolve().parent
BASELINE = "v9_ppo_15360"
V9_COMMIT = "a9a64a608be323057035d12ed4b9a3310db0739e"
SUBMISSION = ROOT.parent / "week14/my_policy_best.onnx"
LEVELS = ("L1", "L2", "L3", "L4", "L5")
METRICS = ("score", "completion", "offtrack_rate", "mean_abs_d")
HASHES = {
    BASELINE: "f81eb8f376ea557eeeb522bbcd1df46a768ed53da9f58bc83d8ed156f2097dc4",
    "v30": "81f19972f7ef17a1eaf150e4516770e45a406c876940b3b470eb91cca36bc09e",
    "tinytrack": "57bf0044d1003fbecc894574881b37629ca01624815bb7d4a44d95d82c7676e8",
}


def run_case(case):
    model, path, level, seed = case
    policy = tt.OnnxPolicy(path, threads=1)
    tracks = ["A", "B", "C"] + tt.level_hidden_tracks(level, (101, 202))
    result = tt.evaluate(policy, tracks, n_episodes=2, seed=seed,
                         **tt.level_eval_kwargs(level, style_seed=7))
    return (model, level, seed), result


def reference(file, models):
    with (ROOT / file).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "confirm" and r["model"] in models:
                if int(r["style"]) != 7 or int(r["episodes"]) != 2:
                    raise ValueError("Incorrect reference protocol")
                yield (r["model"], r["level"], int(r["seed"])), r


def compare(actual, expected, metrics, label):
    errors = [abs(float(actual[m]) - float(expected[m])) for m in metrics]
    if not all(math.isfinite(x) and x <= 1e-6 for x in errors):
        raise ValueError(f"{label} differs from reference: {dict(zip(metrics, errors))}")
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Override v9 from Git history with a local v9 ONNX")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--v30-only", action="store_true")
    args = parser.parse_args()
    if args.v30_only and args.baseline:
        parser.error("--v30-only cannot be combined with --baseline")
    paths = {"v30": SUBMISSION}
    if SUBMISSION.read_bytes() != (ROOT / "best_model.onnx").read_bytes():
        raise ValueError("The Week 14 and research copies of v30 differ")
    if args.v30_only:
        return evaluate(paths, args.workers)
    if args.baseline:
        paths[BASELINE] = args.baseline.resolve()
        return evaluate(paths, args.workers)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v9.onnx"
        try:
            blob = subprocess.check_output(
                ["git", "show", f"{V9_COMMIT}:week14/my_policy_best.onnx"], cwd=ROOT.parent
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            parser.error("Missing v9 history. Use a full clone, --baseline PATH or --v30-only.")
        path.write_bytes(blob)
        paths[BASELINE] = path
        evaluate(paths, args.workers)


def evaluate(paths, workers):
    if tt.__version__ != "0.3.1":
        raise ValueError("Expected TinyTrack 0.3.1")
    for name, path in {**paths, "tinytrack": Path(tt.__file__)}.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
            raise ValueError(f"Check SHA-256 for {name} before comparing scores")
    expected = dict(reference("evaluation_results.csv", paths))
    track_rows = {(key, r["track"]): r for key, r in reference("track_results.csv", paths)}
    cases = [(name, path, level, s) for level in LEVELS for s in range(3) for name, path in paths.items()]
    if len(expected) != len(cases) or len(track_rows) != 5 * len(cases):
        raise ValueError("Incomplete reference tables")
    results = {}
    largest = 0.0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, result in pool.map(run_case, cases):
            largest = max(largest, compare(result, expected[key], METRICS, key))
            if len(result["per_track"]) != 5:
                raise ValueError(f"Missing track in {key}")
            for track, row in result["per_track"].items():
                fields = ("completion", "offtrack_rate", "mean_abs_d", "steps")
                largest = max(largest, compare(row, track_rows[key, track], fields, (key, track)))
            results[key] = result
            print(*key, round(result["score"], 6), flush=True)
    for model in paths:
        scores = [mean(results[model, l, s]["score"] for s in range(3)) for l in LEVELS]
        print(model, "L1-L5", *scores, "mean4", mean(scores[:4]), "mean5", mean(scores))
    print("Maximum absolute difference from archived results", largest)


if __name__ == "__main__":
    main()
