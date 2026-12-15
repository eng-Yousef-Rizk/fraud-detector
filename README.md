# Distributed Credit Card Fraud Detection with Apache Spark MLlib
Distributed fraud detection pipeline on a multi-node Docker Spark cluster comparing class imbalance strategies (No Handling vs. Class Weights vs. Undersampling) with a 2.8x speedup on 4 workers.

## 1. Team — Fraud Detectors
* **Yousef Rizk** (`@eng-Yousef-Rizk`) — Cluster Setup & Spark MLlib Pipeline
* **<Member 2 Name>** (`@<github-handle-2>`) — Benchmarks & Correctness Testing
* **<Member 3 Name>** (`@<github-handle-3>`) — Documentation, Architecture & Presentation
* **<Member 4 Name>** (`@<github-handle-4>`) — Data Preprocessing & Evaluation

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
