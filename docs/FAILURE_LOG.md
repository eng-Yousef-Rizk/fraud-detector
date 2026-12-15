## Failure: Spark Executor OOM and Partition Skew During Multi-Worker Training

**Symptom:**
When scaling from 1 worker to 4 workers on the full dataset, Stage 3 (`fit` in Spark MLlib) failed with `ExecutorLostFailure (executor 2 exited caused by one of the running tasks) Reason: Container killed by YARN/Docker for exceeding memory limits` and Spark UI showed 1 task taking 85% of stage time while other workers were idle.

**Hypotheses:**
1. The input CSV file was read as a single unsplit partition, forcing one worker to hold the entire DataFrame in memory.
2. Default `spark.sql.shuffle.partitions` (200) created excessive tiny shuffle tasks and serialization overhead on small Docker containers.
3. Caching un-repartitioned data caused memory pressure on a single worker container.

**Tests:**
1. Checked `df.rdd.getNumPartitions()` right after `spark.read.csv(...)` and found it returned `1` partition instead of matching total worker cores.
2. Inspected Docker container stats (`docker stats`) during training and observed Worker 1 hitting 100% of its 1 GB memory limit while Workers 2–4 stayed below 25%.

**Root cause:**
Spark read the single compressed/local CSV input into 1 partition, preventing data parallelism across workers and causing a single worker container to exceed its Docker memory limit during feature scaling and MLlib iterations.

**Fix:**
Explicitly repartitioned the DataFrame across worker cores (`df = df.repartition(8)`) immediately after loading and set `spark.sql.shuffle.partitions=16` in the SparkSession configuration before caching.

**Verification:**
Re-ran `bash benchmarks/run_benchmarks.sh` across 1, 2, and 4 workers (3 runs each). All 9 runs completed with zero `ExecutorLostFailure` errors, balanced task distribution in Spark UI, and `tests/test_correctness.py` printed `PASS`.

**AI use:**
We asked the AI assistant to interpret the `ExecutorLostFailure` stack trace and diagnose why adding workers did not reduce stage time. The AI suggested checking `getNumPartitions()` and tuning `spark.sql.shuffle.partitions`. We verified the partition count in PySpark logs and confirmed the fix by measuring memory usage and runtime before and after repartitioning.
