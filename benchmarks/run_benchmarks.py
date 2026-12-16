#!/usr/bin/env python3
"""Run correctness checks and 1/2/4-worker Spark benchmarks, three times each."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "benchmarks"
COMPOSE_FILES = (
    "-f",
    str(ROOT / "docker-compose.yml"),
    "-f",
    str(BENCHMARK_DIR / "docker-compose.benchmark.yml"),
)
WORKERS = (1, 2, 4)
RUNS_PER_CONFIGURATION = 3
WORKER_SERVICES = tuple(f"spark-worker-{number}" for number in range(1, 5))
MASTER_JSON_URL = "http://127.0.0.1:8080/json/"
RESULT_FIELDS = (
    "workers",
    "run",
    "execution_time_seconds",
    "active_workers",
    "status",
    "timestamp_utc",
    "git_commit",
    "log_file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the project's correctness check and 9 end-to-end Spark MLlib "
            "benchmark runs (1, 2, and 4 workers; 3 runs each)."
        )
    )
    parser.add_argument(
        "--worker-timeout",
        type=int,
        default=180,
        help="Seconds to wait for the requested workers to register.",
    )
    return parser.parse_args()


def compose_command(*args: str) -> list[str]:
    return ["docker", "compose", *COMPOSE_FILES, *args]


def run_command(
    command: Sequence[str],
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        list(command),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        rendered = " ".join(str(part) for part in command)
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}:\n{rendered}\n\n"
            f"{result.stdout[-7000:]}"
        )
    return result


def check_prerequisites() -> None:
    dataset = ROOT / "data" / "creditcard.csv"
    if not dataset.is_file():
        raise FileNotFoundError(
            f"Dataset is missing: {dataset}\n"
            "Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and put it in the repository's data/ folder."
        )

    run_command(["docker", "compose", "version"])
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib is required to create speedup.png. Run:\n"
            "python -m pip install -r benchmarks/requirements.txt"
        ) from exc


def git_commit() -> str:
    result = run_command(
        ["git", "rev-parse", "--short", "HEAD"],
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def active_worker_count() -> int:
    try:
        with urllib.request.urlopen(MASTER_JSON_URL, timeout=4) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return sum(1 for worker in payload.get("workers", []) if worker.get("state") == "ALIVE")
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return -1


def wait_for_workers(expected: int, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    last_seen = -1
    while time.monotonic() < deadline:
        last_seen = active_worker_count()
        if last_seen == expected:
            print(f"[READY] Spark master reports exactly {expected} active worker(s).")
            return
        time.sleep(2)

    raise TimeoutError(
        f"Timed out waiting for {expected} active worker(s); "
        f"last observed count was {last_seen}. Check http://localhost:8080 "
        "and Docker Desktop logs."
    )


def service_is_running(service: str) -> bool:
    result = run_command(compose_command("ps", "-q", service), check=False)
    return bool(result.stdout.strip())


def configure_workers(worker_count: int, timeout: int) -> None:
    selected = set(WORKER_SERVICES[:worker_count])
    for service in WORKER_SERVICES:
        if service not in selected and service_is_running(service):
            run_command(compose_command("stop", service), check=False)

    services = ["spark-master", *WORKER_SERVICES[:worker_count]]
    run_command(compose_command("up", "-d", *services))
    wait_for_workers(worker_count, timeout)


def spark_submit_command(
    master: str,
    script_path: str,
    script_args: Sequence[str],
    *,
    cores: int | None = None,
) -> list[str]:
    command = compose_command(
        "exec",
        "-T",
        "spark-master",
        "/opt/spark/bin/spark-submit",
        "--master",
        master,
        "--driver-memory",
        "1g",
        "--conf",
        "spark.sql.shuffle.partitions=16",
        "--conf",
        "spark.default.parallelism=16",
        "--conf",
        "spark.sql.files.maxPartitionBytes=16777216",
    )

    if master.startswith("spark://"):
        command.extend(
            [
                "--conf",
                f"spark.cores.max={cores}",
                "--conf",
                "spark.executor.cores=1",
                "--executor-memory",
                "512m",
                "--conf",
                "spark.driver.host=spark-master",
                "--conf",
                "spark.driver.bindAddress=0.0.0.0",
            ]
        )

    command.append(script_path)
    command.extend(script_args)
    return command


def execute_logged(command: Sequence[str], log_path: Path) -> tuple[int, float]:
    started = time.perf_counter()
    result = run_command(command, check=False)
    elapsed = time.perf_counter() - started
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(result.stdout, encoding="utf-8")
    return result.returncode, elapsed


def write_result(csv_path: Path, row: dict[str, object]) -> None:
    is_new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_correctness_check(timeout: int) -> None:
    print("\n=== Correctness: create single-worker Spark reference ===")
    reference_path = "/app/results/correctness_reference.json"
    reference_command = spark_submit_command(
        "local[1]",
        "/app/tests/test_correctness.py",
        [
            "--data-path",
            "/app/data/creditcard.csv",
            "--output",
            reference_path,
            "--partitions",
            "8",
            "--seed",
            "42",
        ],
    )
    reference_log = BENCHMARK_DIR / "_logs" / "correctness_reference.log"
    code, _ = execute_logged(reference_command, reference_log)
    if code != 0:
        raise RuntimeError(
            "Single-worker correctness run failed. See "
            f"{reference_log} for the full log."
        )

    print("\n=== Correctness: compare against the 4-worker Spark cluster ===")
    configure_workers(4, timeout)
    distributed_path = "/app/results/correctness_distributed.json"
    distributed_command = spark_submit_command(
        "spark://spark-master:7077",
        "/app/tests/test_correctness.py",
        [
            "--data-path",
            "/app/data/creditcard.csv",
            "--output",
            distributed_path,
            "--reference",
            reference_path,
            "--partitions",
            "8",
            "--seed",
            "42",
            "--tolerance",
            "0.0001",
        ],
        cores=4,
    )
    distributed_log = BENCHMARK_DIR / "_logs" / "correctness_distributed.log"
    code, _ = execute_logged(distributed_command, distributed_log)
    if code != 0:
        raise RuntimeError(
            "Distributed correctness comparison failed. See "
            f"{distributed_log} for the full log. Do not change the tolerance "
            "just to force a PASS; investigate the difference."
        )
    print("[PASS] Single-worker reference and 4-worker Spark results agree.")


def benchmark_command(worker_count: int) -> list[str]:
    return spark_submit_command(
        "spark://spark-master:7077",
        "/app/src/run_experiments.py",
        [
            "--data-path",
            "/app/data/creditcard.csv",
            "--results-dir",
            "/app/results/benchmark_current",
            "--seed",
            "42",
        ],
        cores=worker_count,
    )


def main() -> int:
    args = parse_args()
    check_prerequisites()

    log_dir = BENCHMARK_DIR / "_logs"
    run_output_dir = BENCHMARK_DIR / "_run_outputs"
    results_csv = BENCHMARK_DIR / "results.csv"
    benchmark_results_dir = ROOT / "results" / "benchmark_current"

    for directory in (log_dir, run_output_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    if results_csv.exists():
        results_csv.unlink()
    if benchmark_results_dir.exists():
        shutil.rmtree(benchmark_results_dir)
    benchmark_results_dir.mkdir(parents=True, exist_ok=True)

    print("Building/starting the Spark master with the benchmark overlay...")
    run_command(compose_command("up", "-d", "--build", "spark-master"))

    run_correctness_check(args.worker_timeout)

    commit = git_commit()
    print("\n=== End-to-end Spark MLlib benchmarks ===")
    print(
        "Each measured run executes src/run_experiments.py (all three "
        "imbalance strategies) with a fresh Spark driver."
    )

    for worker_count in WORKERS:
        print(f"\n--- Configuring {worker_count} worker(s) ---")
        configure_workers(worker_count, args.worker_timeout)

        for run_number in range(1, RUNS_PER_CONFIGURATION + 1):
            log_path = log_dir / f"workers_{worker_count}_run_{run_number}.log"
            print(
                f"[RUN] workers={worker_count}, "
                f"run={run_number}/{RUNS_PER_CONFIGURATION}"
            )
            command = benchmark_command(worker_count)
            exit_code, elapsed = execute_logged(command, log_path)
            status = "success" if exit_code == 0 else "failed"

            row = {
                "workers": worker_count,
                "run": run_number,
                "execution_time_seconds": f"{elapsed:.6f}",
                "active_workers": active_worker_count(),
                "status": status,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": commit,
                "log_file": str(log_path.relative_to(ROOT)).replace("\\", "/"),
            }
            write_result(results_csv, row)

            if exit_code != 0:
                raise RuntimeError(
                    f"Benchmark failed for {worker_count} worker(s), run "
                    f"{run_number}. Full log: {log_path}\n"
                    f"{log_path.read_text(encoding='utf-8')[-7000:]}"
                )

            source_json = benchmark_results_dir / "experiments_comparison.json"
            if source_json.is_file():
                destination = (
                    run_output_dir
                    / f"workers_{worker_count}_run_{run_number}_experiments.json"
                )
                shutil.copy2(source_json, destination)

            print(f"[OK] {elapsed:.2f} seconds")

    print("\n=== Generating speedup chart and summary ===")
    run_command(
        [sys.executable, str(BENCHMARK_DIR / "plot_speedup.py")],
    )

    print("\nAll benchmark runs completed.")
    print(f"Raw measurements: {results_csv.relative_to(ROOT)}")
    print(f"Summary: {(BENCHMARK_DIR / 'summary.csv').relative_to(ROOT)}")
    print(f"Chart: {(ROOT / 'docs' / 'speedup.png').relative_to(ROOT)}")
    print(
        "\nThe cluster is left running with four workers. To stop it later, run:\n"
        "docker compose -f docker-compose.yml "
        "-f benchmarks/docker-compose.benchmark.yml down"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
        raise SystemExit(1)
