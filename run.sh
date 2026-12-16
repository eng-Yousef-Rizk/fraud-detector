#!/usr/bin/env bash
# One entry point.  Usage: bash run.sh {up|split|serial|run|test|bench|down}
set -euo pipefail
cd "$(dirname "$0")"
WORKERS="${WORKERS:-2}"
case "${1:-}" in
  up)     docker compose up -d --build --scale spark-worker="$WORKERS" --remove-orphans ;;
  split)  python3 data/make_split.py ;;
  serial) python3 src/serial/run_serial.py ;;
  run)    docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
            --conf spark.executor.memory=768m /app/src/distributed/run_experiments.py \
            --split-file /app/data/split_manifest.csv --results-dir /app/results/cluster ;;
  test)   docker exec spark-master python3 /app/tests/test_correctness.py --master spark://spark-master:7077 ;;
  bench)  bash benchmarks/run_benchmarks.sh ;;
  down)   docker compose down ;;
  *) echo "usage: bash run.sh {up|split|serial|run|test|bench|down}"; exit 1 ;;
esac
