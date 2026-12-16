# Failure Log

Real problems we hit while building and measuring this project, each with the evidence we used. Times are from our machine (Windows, Docker Desktop, WSL2).

## F1. Official Spark image has no numpy
* **Symptom:** the first MLlib job on the official `spark:4.0.5-python3` image failed with `ModuleNotFoundError: No module named 'numpy'`.
* **Hypotheses:** (a) wrong Python used inside the container; (b) numpy missing from the image.
* **Tests:** ran `python3 -c "import numpy"` inside the container; checked `python3 --version` (3.10.12).
* **Root cause:** the official image ships PySpark but not numpy, which `pyspark.ml` needs.
* **Fix:** own `Dockerfile` (`FROM spark:4.0.5-python3`) that pip-installs pinned numpy and pandas (later also scikit-learn and matplotlib). Added `--default-timeout` and `--retries` because the download was slow.
* **Verification:** MLlib jobs run; image `fraud-spark:4.0.5` is used by all containers.
* **AI use:** the AI suggested checking the import first; we ran the command and read the error ourselves.

## F2. Different train/test split in every run
* **Symptom:** Spark runs of the same code gave different set sizes: the first run had train 199,775 and 81 fraud in the test set (local mode), a later run on the cluster had train 199,729 and 70 test frauds.
* **Hypotheses:** (a) data changed; (b) `randomSplit` is not reproducible when partitioning changes.
* **Tests:** compared the printed "Dataset split summary" line between runs.
* **Root cause:** `DataFrame.randomSplit(seed=42)` depends on how rows are partitioned, so a different runtime gives different rows. It is also not stratified. Serial and Spark results could not be compared on the same rows.
* **Fix:** one split file `data/split_manifest.csv` (80/20 stratified, seed 42) created by `data/make_split.py`; Spark joins it by row number, scikit-learn indexes with it.
* **Verification:** all runs after the fix print `train=227,845 (fraud=394) ... test=56,962 (fraud=98)`.
* **AI use:** the AI proposed the manifest idea; we implemented and checked it on the real data.

## F3. The "cluster" run was actually local mode
* **Symptom:** after submitting with `--master spark://spark-master:7077` the output JSON said `"spark_master": "local[*]"`, the log said `Starting executor ID driver`, and the Spark UI showed no new application.
* **Hypotheses:** (a) wrong master URL; (b) workers not registered; (c) our code overrides the master.
* **Tests:** UI showed workers ALIVE (so not b); the URL was typed correctly (so not a); read `_build_spark_session` in `run_experiments.py`.
* **Root cause:** the code created a Python-side `SparkConf()` (which is empty) to check whether a master was set, found none, and forced `local[*]`.
* **Fix:** removed the fallback; the master now comes from `spark-submit`.
* **Verification:** log shows `Connecting to master spark://spark-master:7077`, JSON says `spark://spark-master:7077`, and the application is listed under Completed Applications in the UI.
* **AI use:** the AI spotted the cause from our pasted output; we made and tested the change.

## F4. Correctness test could not read its split file on the cluster
* **Symptom:** `FAILED_READ_FILE.FILE_NOT_EXIST ... file:///tmp/correctness_.../split_manifest.csv` from an executor.
* **Hypotheses:** file not written; file written but not visible to executors.
* **Tests:** the test had printed "wrote /tmp/correctness_.../split_manifest.csv" in the master container.
* **Root cause:** `/tmp` is private to each container; executors run in other containers.
* **Fix:** temporary files are written under `results/` (mounted at `/app/results` in all containers).
* **Verification:** the test then printed `PASS` with 4 executors.

## F5. Four workers: `Cannot allocate memory`
* **Symptom:** every benchmark run with 4 workers failed with `FSError: java.io.IOException: Cannot allocate memory` while reading the CSV.
* **Hypotheses:** (a) executor memory too small for data; (b) the Docker VM had too little RAM for 4 workers + driver.
* **Tests:** `docker info --format "RAM={{.MemTotal}}"` gave 3.99 GB. 4 workers x 1 GB + driver + master exceeds that. 1 and 2 workers ran fine.
* **Root cause:** Docker Desktop's WSL2 VM had 3.99 GB.
* **Fix:** `%USERPROFILE%\.wslconfig` with `memory=5GB`, `swap=4GB`, then `wsl --shutdown` and restarting Docker.
* **Verification:** `docker info` shows 5.16 GB; all 9 benchmark runs completed (UI: 10 completed applications with 1, 2 and 4 cores).

## F6. Benchmark script bookkeeping
* **Symptom:** (a) PowerShell stopped on a harmless Docker warning; (b) a failed run still wrote a row with a copied number; (c) the plot script printed `NaN`.
* **Root cause:** (a) `$ErrorActionPreference="Stop"` turns stderr into errors; (b) the script did not check that the result file existed; (c) PowerShell wrote the CSV header and rows in different encodings.
* **Fix:** error preference `Continue`, explicit check that the result file exists, CSV rewritten as ASCII.
* **Verification:** `benchmarks/summary.csv` has real medians for 1, 2 and 4 workers.

## F7. Documentation claimed results we never measured (removed)
* **Symptom:** the first README, slides and failure log contained numbers (for example a 2.8x speedup, recall 0.86, a YARN out-of-memory story) that no file in the repository supported, plus a test file that did not exist.
* **Root cause:** documentation was written before the experiments existed.
* **Fix:** everything was replaced by measured values with source files; unsupported claims were deleted.

## AI use
We used an AI assistant (Claude) to read our logs, propose causes, and draft code and documents. For each entry we ran the commands ourselves, pasted the real output back, and kept only changes we could verify. The AI did not run the experiments; all measurements come from our machine.
