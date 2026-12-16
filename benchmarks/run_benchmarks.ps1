# Windows PowerShell version of run_benchmarks.sh. Run from the repo root.
#   powershell -ExecutionPolicy Bypass -File benchmarks\run_benchmarks.ps1
$ErrorActionPreference = "Continue"
$out = "benchmarks/results.csv"
"workers,run,wall_seconds,train_seconds_sum" | Out-File -Encoding ascii $out
New-Item -ItemType Directory -Force results | Out-Null

foreach ($n in 1,2,4) {
  Write-Host "== scaling to $n worker(s) =="
  docker compose up -d --scale spark-worker=$n --remove-orphans
  Start-Sleep -Seconds 15
  foreach ($r in 1,2,3) {
    $dir = "results/bench/w${n}_r${r}"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    docker exec spark-master /opt/spark/bin/spark-submit `
      --master spark://spark-master:7077 `
      --total-executor-cores $n --executor-cores 1 `
      --conf spark.executor.memory=768m `
      /app/src/distributed/run_experiments.py `
      --split-file /app/data/split_manifest.csv `
      --data-path /app/data/creditcard.csv `
      --results-dir "/app/$dir" *> "results/bench_w${n}_r${r}.log"
    $sw.Stop()
    if ($LASTEXITCODE -ne 0) { throw "run failed: workers=$n run=$r (see results/bench_w${n}_r${r}.log)" }
    $wall = [math]::Round($sw.Elapsed.TotalSeconds, 2)
    $train = [math]::Round((Import-Csv "$dir/experiments_comparison.csv" | ForEach-Object { [double]$_.training_time_seconds } | Measure-Object -Sum).Sum, 2)
    "$n,$r,$wall,$train" | Tee-Object -FilePath $out -Append
  }
}
docker exec spark-master python3 benchmarks/plot_speedup.py
