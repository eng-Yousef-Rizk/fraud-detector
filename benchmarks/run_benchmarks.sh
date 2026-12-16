#!/usr/bin/env bash
# Strong-scaling benchmark: 1, 2, 4 Spark workers x 3 runs each, same data and code.
# Output: benchmarks/results.csv  (workers,run,wall_seconds,train_seconds_sum)
# Run from the repo root, with Docker running.  Usage: bash benchmarks/run_benchmarks.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=benchmarks/results.csv
echo "workers,run,wall_seconds,train_seconds_sum" > "$OUT"

for N in 1 2 4; do
  echo "== scaling to $N worker(s) =="
  docker compose up -d --scale spark-worker="$N" --remove-orphans
  sleep 15   # let workers register with the master
  for R in 1 2 3; do
    DIR="results/bench/w${N}_r${R}"
    START=$(date +%s.%N)
    docker exec spark-master /opt/spark/bin/spark-submit \
      --master spark://spark-master:7077 \
      --total-executor-cores "$N" --executor-cores 1 \
      --conf spark.executor.memory=768m \
      /app/src/distributed/run_experiments.py \
      --split-file /app/data/split_manifest.csv \
      --data-path /app/data/creditcard.csv \
      --results-dir "/app/$DIR" > "results/bench_w${N}_r${R}.log" 2>&1
    END=$(date +%s.%N)
    WALL=$(python3 -c "print(round($END-$START,2))")
    TRAIN=$(docker exec spark-master python3 -c "import pandas as pd;print(round(pd.read_csv('/app/$DIR/experiments_comparison.csv')['training_time_seconds'].sum(),2))")
    echo "$N,$R,$WALL,$TRAIN" | tee -a "$OUT"
  done
done
docker exec spark-master python3 benchmarks/plot_speedup.py
