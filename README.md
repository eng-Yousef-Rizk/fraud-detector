# Fraud Detectors: Imbalanced Fraud Detection with Apache Spark MLlib

Distributed fraud detection on a Docker-based Apache Spark standalone cluster. We compare three ways of handling the extreme class imbalance in credit-card fraud (no handling, class weights, random undersampling) and judge them by **fraud-class precision, fraud-class recall and training time, not accuracy**. Every number in this README comes from a file in this repository.

## 1. Team: Fraud Detectors

| Member | GitHub | Part |
| :--- | :--- | :--- |
| Yousef Rizk | `@eng-Yousef-Rizk` | Repository, structure, README skeleton (repo owner) |
| Yasseen Kamal | `@yasseenkamal` | Spark Docker cluster, serial baseline script, shared split, correctness test, benchmarks, restructure, run.sh |
| Yousef M. Aboelenen | n/a | Serial baseline (first version, notebook) |
| Ibrahim Essam | `@zoseribrahiim` | Extension choice (imbalance strategy comparison) |
| Yasser A. Gomaa | n/a | Spark MLlib experiments (`src/distributed/`) |
| Ibrahim Ashraf | `@ibrahim-ashraf597` | Documentation and slides |
| Youssef Hany | `@youssef-hany-0` | First draft of testing and benchmark scripts (PR #2) |

Exact per-file ownership is in [CONTRIBUTIONS.md](CONTRIBUTIONS.md) and matches `git log`.

**Course:** SCx61 Distributed Computing, BFCAI, Benha University, Fall 2026.

## 2. Demo
* **Demo video:** TODO add link (3 to 4 minutes: cluster up, run, test PASS, benchmark chart).
* Screenshots of the running cluster are in [docs/screenshots/](docs/screenshots/).

## 3. The Problem
In the Kaggle Credit Card Fraud dataset (284,807 transactions) only **492 are fraud (0.173%)**. A model that predicts "legitimate" for everything scores about **99.83% accuracy** and catches **0%** of the fraud. Accuracy therefore says almost nothing here. We measure how many frauds we catch (recall), how many of our alerts are real (precision) and how long training takes.

## 4. Architecture
![Architecture](docs/architecture.png)

* One Docker image `fraud-spark:4.0.5` (official `spark:4.0.5-python3` plus numpy, pandas, scikit-learn, matplotlib).
* `spark-master` container: Spark Master (port 7077, UI 8080). We start jobs with `spark-submit` from inside this container, so the **driver runs in the master container** (client mode).
* `spark-worker` containers: scaled with `docker compose up --scale spark-worker=N`. Each worker has 1 core and 1 GB; each executor gets 768 MB.
* The repository folder is mounted at `/app` in every container, so all executors read the same code, data and split file.
* **Important honesty note:** all containers run on **one physical machine** (Docker Desktop, WSL2). The workers are separate processes with separate memory, but they share the same CPU, RAM and disk. This is a distributed *setup*, not a multi-machine cluster.

## 5. Quick Start
Requirements: Docker Desktop (give it at least 5 GB RAM if you want 4 workers) and the dataset `data/creditcard.csv` from Kaggle (not stored in Git, 150 MB; `data/download.sh` fetches it with your own Kaggle credentials, see `.env.example`).

```bash
git clone https://github.com/eng-Yousef-Rizk/fraud-detector.git && cd fraud-detector
docker compose up -d --build --scale spark-worker=2     # start the cluster
docker exec spark-master python3 data/make_split.py      # shared 80/20 stratified split
docker exec spark-master python3 src/serial/run_serial.py   # serial baseline (1 process)
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  --conf spark.executor.memory=768m /app/src/distributed/run_experiments.py \
  --split-file /app/data/split_manifest.csv --results-dir /app/results/cluster_2workers
docker exec spark-master python3 tests/test_correctness.py --master spark://spark-master:7077
docker compose down
```
`run.sh` wraps the same steps (`bash run.sh up|split|serial|run|test|bench|down`). On Windows PowerShell the benchmark is `powershell -ExecutionPolicy Bypass -File benchmarks\run_benchmarks.ps1`.
The Spark UI is at http://localhost:8080. A 5000-row sample (all 492 frauds + 4,508 legitimate rows, 2.6 MB) is in `data/sample/` and is what the correctness test uses.

## 6. Results and Scaling Benchmarks

### Same split everywhere
80/20 stratified split with seed 42, saved once in `data/split_manifest.csv` and used by both the serial and the Spark code: train 227,845 rows (394 fraud), test 56,962 rows (98 fraud). Threshold 0.5, scaler fitted on train only, class weights and undersampling computed on train only.

### Scaling (Spark standalone, full dataset, 3 runs each, median)
Source: `benchmarks/results.csv`, `benchmarks/summary.csv`, chart `docs/speedup.png`.

| Workers (1 core each) | Whole job, median (s) | Speedup T1/TN | Efficiency | Sum of 3 model-fit times, median (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 | 87.42 | 1.00 | 1.00 | 27.67 |
| 2 | 84.05 | 1.04 | 0.52 | 28.36 |
| 4 | 139.97 | 0.63 | 0.16 | 58.21 |

![Speedup](docs/speedup.png)

**We did not get a speedup.** Two workers are about the same as one, and four workers are slower. Likely reasons (our interpretation, not separately proven):
1. All workers share one machine, so extra workers split the same CPU and memory with the driver and each other instead of adding hardware.
2. The dataset is small (150 MB), so fixed costs (JVM start, reading the CSV, scheduling, shuffles) are a large part of each run.
3. Every executor reads the CSV through a Windows folder mounted into Docker, and more executors reading at once makes the fit times grow too (27.7 s to 58.2 s).

A real speedup would need more data and separate machines.

## 7. Our Extension: Imbalanced Classification Strategy Comparison
* **Problem:** fraud is under 1% of transactions, so a model that never catches fraud still scores 99% accuracy.
* **Concept used:** Spark MLlib `LogisticRegression` trained on the cluster, with class weights (`weightCol`) or undersampling.
* **What we built:** three experiments on the same split: (1) no handling, (2) balanced class weights (about 0.50 for legitimate and 289.2 for fraud, computed from the train counts), (3) random undersampling of legitimate train rows to 1:1.
* **Proof (fraud class, test set of 56,962 rows with 98 frauds), Spark on the cluster, `results/cluster_2workers/experiments_comparison.csv`:**

| Strategy | Precision | Recall | Accuracy | TP | FP | FN | Fit time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No handling | 0.8312 | 0.6531 | 0.9992 | 64 | 13 | 34 | 14.50 |
| Class weights | 0.0612 | 0.9184 | 0.9756 | 90 | 1,381 | 8 | 14.80 |
| Random undersampling | 0.0336 | 0.9184 | 0.9544 | 90 | 2,587 | 8 | 5.10 |

* **Reading it:** raising recall from 0.65 to 0.92 catches 26 more frauds, but costs 1,368 to 2,574 extra false alarms. The model with the best accuracy (no handling, 99.92%) is not the one that catches the most fraud. Undersampling trains fastest because it fits on only 788 rows (394 + 394).
* **Probability calibration:** undersampling distorts predicted probabilities. Applying the correction from Dal Pozzolo et al. (2015) with beta = 394/227,451 = 0.001732 raised precision from about 0.03 to about 0.29 with recall about 0.86 in our cluster run (calibration details are stored in the JSON file next to the CSV).
* **Run-to-run note:** repeated cluster runs differ slightly (for example class weights gave 1,380 and 1,381 false positives in two runs) because of random sampling and the order of floating-point sums across partitions. Conclusions do not change.

## 8. Correctness
`tests/test_correctness.py` runs the **serial scikit-learn** version and the **Spark** version on the same 5000-row sample and the same split, then compares precision and recall per experiment. The libraries use different optimisers and a different random subset for undersampling, so the test allows an explicit tolerance (0.03 baseline, 0.05 class weights, 0.10 undersampling). Result on the cluster (4 executors), printed `PASS`:

| Experiment | Metric | Serial | Spark | Difference |
| :--- | :--- | :---: | :---: | :---: |
| baseline | precision | 0.9655 | 0.9655 | 0.0000 |
| baseline | recall | 0.8571 | 0.8571 | 0.0000 |
| class_weights | precision | 0.8131 | 0.8131 | 0.0000 |
| class_weights | recall | 0.8878 | 0.8878 | 0.0000 |
| random_undersampling | precision | 0.7190 | 0.7273 | 0.0083 |
| random_undersampling | recall | 0.8878 | 0.8980 | 0.0102 |

On the full dataset the serial script (`results/serial.csv`) gives baseline precision 0.8289 / recall 0.6429, class weights 0.0606 / 0.9184, undersampling 0.0334 / 0.9286, close to Spark's numbers above.

## 9. What Broke and How We Fixed It
Full evidence in [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md). Summary:
1. The official Spark image has no numpy, so MLlib failed to start; we built our own image.
2. Spark's `randomSplit` gave different splits in different runs, so we use one shared split file.
3. Our runner silently used `local[*]` instead of the cluster; found from the output JSON and the Spark UI.
4. The correctness test wrote its split file to `/tmp` inside the master container, invisible to executors.
5. Four workers ran out of memory until Docker Desktop got 5 GB.

## 10. Limitations and Next Steps
* Workers are containers on one machine, so the scaling result says little about a real cluster.
* The dataset is small; scaling should be repeated on a much larger synthetic dataset.
* One dataset, one model type (logistic regression), one threshold (0.5); no threshold tuning or cost-sensitive evaluation.
* The test set has only 98 frauds, so precision and recall move noticeably with a few predictions.
* Only the three experiments are timed in the benchmark; times include JVM warm-up in the first experiment.
* Next: threshold selection from a precision-recall curve, other models, a multi-machine cluster.

## 11. Tech Stack and Versions
Apache Spark 4.0.5 (Scala 2.13.16, Java 17), PySpark/MLlib, container Python 3.10.12, numpy 2.2.6, pandas 2.2.3, scikit-learn 1.7.2, matplotlib 3.10.3, Docker Compose, Docker Desktop on Windows (WSL2, 8 CPUs, 5 GB RAM for the benchmark).

## 12. Acknowledgements
* Dataset: Machine Learning Group, ULB, "Credit Card Fraud Detection" (Kaggle).
* Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE SSCI 2015.
* Meng et al., *MLlib: Machine Learning in Apache Spark*, JMLR 2016.
* AI assistance: an AI assistant (Claude) helped write and debug code and documentation; the experiments were run by the team and every number comes from the files cited above. See the AI-use notes in `docs/FAILURE_LOG.md`.
