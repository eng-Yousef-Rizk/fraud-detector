"""Correctness test: the Spark (distributed) results must match the serial ones.

Both versions use the SAME rows (data/split_manifest built from the sample),
the same features, threshold 0.5 and seed 42. We compare precision and recall
per experiment and require |serial - spark| <= tolerance.

Tolerances are NOT zero because the two libraries differ in small ways:
  * different optimizers (scikit-learn lbfgs vs Spark MLlib L-BFGS) stop at
    slightly different points;
  * random undersampling draws a different random subset (numpy vs Spark sample),
    so that experiment gets a wider tolerance.

Usage (from repo root):
    python3 tests/test_correctness.py                      # Spark local[2]
    python3 tests/test_correctness.py --master spark://spark-master:7077
Prints PASS or FAIL and exits 0 / 1.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOLERANCE = {"baseline": 0.03, "class_weights": 0.05, "random_undersampling": 0.10}


def spark_cmd(master: str) -> list[str]:
    runner = [str(ROOT / "src/distributed/run_experiments.py")]
    submit = shutil.which("spark-submit") or (
        "/opt/spark/bin/spark-submit" if Path("/opt/spark/bin/spark-submit").exists() else None
    )
    if submit:
        return [submit, "--master", master, "--conf", "spark.executor.memory=768m", *runner]
    return [sys.executable, *runner, "--master", master]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data/sample/creditcard_sample.csv")
    p.add_argument("--master", default="local[2]")
    a = p.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="correctness_", dir=ROOT / "results"))
    manifest = tmp / "split_manifest.csv"
    serial_csv = tmp / "serial.csv"
    py = sys.executable
    subprocess.run([py, str(ROOT / "data/make_split.py"), "--data", str(a.data),
                    "--out", str(manifest)], check=True)
    subprocess.run([py, str(ROOT / "src/serial/run_serial.py"), "--data", str(a.data),
                    "--split-file", str(manifest), "--out", str(serial_csv)],
                   check=True, stdout=subprocess.DEVNULL)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    subprocess.run([*spark_cmd(a.master), "--data-path", str(a.data),
                    "--split-file", str(manifest), "--results-dir", str(tmp / "spark")],
                   check=True, env=env, stdout=subprocess.DEVNULL)

    serial = pd.read_csv(serial_csv).set_index("experiment")
    spark = pd.read_csv(tmp / "spark/experiments_comparison.csv").set_index("experiment")

    ok = True
    print(f"{'experiment':<22}{'metric':<11}{'serial':>8}{'spark':>8}{'diff':>8}{'tol':>7}  result")
    for exp, tol in TOLERANCE.items():
        for metric in ("precision", "recall"):
            s, d = float(serial.loc[exp, metric]), float(spark.loc[exp, metric])
            good = abs(s - d) <= tol
            ok &= good
            print(f"{exp:<22}{metric:<11}{s:>8.4f}{d:>8.4f}{abs(s - d):>8.4f}{tol:>7.2f}  "
                  f"{'ok' if good else 'MISMATCH'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
