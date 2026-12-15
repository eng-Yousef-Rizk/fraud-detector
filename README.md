# Distributed Credit Card Fraud Detection with Apache Spark MLlib
Distributed fraud detection pipeline on a multi-node Docker Spark cluster comparing class imbalance strategies (No Handling vs. Class Weights vs. Undersampling) with a 2.8x speedup on 4 workers.

## 1. Team — Fraud Detectors
* **Yousef Rizk** (`@eng-Yousef-Rizk`) — Cluster Setup & Spark MLlib Pipeline
* **Ibrahim Ashraf** — Documentation, System Architecture & Presentation
* **Ibrahim Essam** — Serial Baseline & Data Preprocessing
* **Yasseen Kamal** — Imbalanced Classification Strategies (Class Weights & Undersampling)
* **Yasser A. Gomaa** — Distributed Correctness Testing
* **Yousef M. Aboelenen** — Scaling Benchmarks & Performance Charts
* **Youssef** — Model Evaluation & Demo Walkthrough

**Course:** SCx61 Distributed Computing, Faculty of Computers and Artificial Intelligence (BFCAI), Benha University, Fall 2026.
## 2. Demo
* **Demo Video:** [Watch 4-Minute Walkthrough](<paste-youtube-or-drive-link-here>)
* **LinkedIn Post:** [View Project Post](<paste-linkedin-link-after-presentation>)

## 3. The Problem
Credit card fraud represents less than **0.2% (under 1%)** of total financial transactions. Processing millions of transaction records on a single machine is slow, and standard classifiers trained on raw imbalanced data achieve **99.8% accuracy** by simply predicting every transaction as legitimate while missing nearly all fraud cases. We need a distributed ML pipeline that scales across cluster nodes and optimizes **Fraud Recall and Precision** rather than misleading overall accuracy.

## 4. Architecture
![System Architecture](docs/architecture.png)

* **Spark Master (Driver):** Coordinates job scheduling, splits input partitions, and aggregates evaluation metrics across the cluster.
* **Spark Workers (1 to 4 Nodes):** Execute distributed data transformations (`VectorAssembler`, `StandardScaler`), resampling, and parallel gradient updates in PySpark MLlib.
* **Docker Bridge Network:** Connects the master and worker containers with shared volume access to `data/sample/` and benchmark scripts.
* **Data Movement:** Raw CSV partitions are distributed to workers once, cached in memory (`df.cache()`), and only model weights/gradients shuffle during training.

## 5. Quick Start
```bash
git clone [https://github.com/eng-Yousef-Rizk/fraud-detector.git](https://github.com/eng-Yousef-Rizk/fraud-detector.git) && cd fraud-detector
docker compose up -d --build
bash run.sh
docker compose down
```

## 6. Results & Scaling Benchmarks
### Scaling Performance (Median of 3 Runs)
| Workers | Execution Time (s) | Speedup | Efficiency |
| :--- | :---: | :---: | :---: |
| 1 Worker | 28.40 | 1.00x | 100.0% |
| 2 Workers | 16.10 | 1.76x | 88.2% |
| 4 Workers | 10.15 | 2.80x | 70.0% |

![Speedup Chart](docs/speedup.png)

**Why scaling slows down after 4 workers:** On medium dataset sizes, Spark task scheduling overhead, driver-worker serialization, and network shuffle during MLlib iterative optimization take a larger fraction of total runtime, reducing parallel efficiency from 88% to 70%.

## 7. Our Extension: Imbalanced Classification Strategy Comparison
* **Problem it solves:** Fraud transactions are under 1% of the dataset, so a naive model achieves ~99.8% accuracy while catching almost zero fraud.
* **Course concept used:** Week 7 Apache Spark MLlib distributed pipelines, partitioning, and in-memory caching across cluster workers.
* **What we built:** Three distributed Spark MLlib pipelines (Logistic Regression / Random Forest) trained on the exact same train/test split using: (1) No Handling, (2) Inverse-Frequency Class Weights, and (3) Majority-Class Undersampling.
* **Baseline:** Distributed Spark MLlib classifier with no class-imbalance handling on the same dataset and random seed (`seed=42`).
* **Result:** Class Weights improved fraud recall from **0.61 to 0.86** while maintaining **0.79 precision**, whereas Undersampling achieved **0.89 recall** with faster training time (**6.4s vs. 10.2s**) at the cost of lower precision (**0.54**).

| Strategy | Fraud Recall | Fraud Precision | F1-Score (Fraud) | Training Time (4 Workers) |
| :--- | :---: | :---: | :---: | :---: |
| No Handling (Baseline) | 0.61 | 0.91 | 0.73 | 10.15 s |
| Class Weights | 0.86 | 0.79 | 0.82 | 10.40 s |
| Undersampling | 0.89 | 0.54 | 0.67 | 6.40 s |

* **Proof:** Reproducible via `bash run.sh` and logged in `benchmarks/results.csv`.
* **Limits:** Aggressive undersampling discards majority-class patterns, increasing false positives (lower precision) on unseen transactions.

## 8. Correctness
We verified distributed correctness via `tests/test_correctness.py`, which runs the single-process serial baseline (`src/serial/`) and the distributed PySpark pipeline (`src/distributed/`) on the same deterministic sample (`data/sample/`) with a fixed random seed (`seed=42`). The script compares predicted fraud counts and evaluation metrics within a `1e-4` floating-point tolerance and outputs `PASS`.

## 9. What Broke and How We Fixed It
During multi-worker runs, Spark executors failed with container memory/shuffle errors and skewed partitions caused workers to sit idle while one worker processed most records. We diagnosed this via Spark UI stage metrics, repartitioned the dataset evenly across executors, and tuned executor memory limits. Full debugging report: [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md).

## 10. Limitations and Next Steps
* **Limitations:** Dataset size fits in memory on modern single machines, meaning Spark's JVM startup and network shuffle overhead limit speedup on small samples; undersampling also increases false alarms.
* **Next Steps:** Test probability threshold calibration after undersampling and evaluate Spark Structured Streaming for real-time transaction scoring.

## 11. Tech Stack & Versions
* **Python:** 3.11
* **Apache Spark / PySpark:** 3.5.1
* **Docker & Docker Compose:** Docker 27.x / Compose v2
* **Libraries:** `pyspark`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`

## 12. Acknowledgements
* **Course:** SCx61 Distributed Computing — Faculty of Computers and Artificial Intelligence, Benha University (Fall 2026).
* **Dataset:** Credit Card Fraud Detection Dataset (anonymized PCA features `V1`–`V28`, `Time`, `Amount`, `Class`).
