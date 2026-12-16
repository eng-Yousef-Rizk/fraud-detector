# Spark cluster

The cluster is defined by `docker-compose.yml` and `Dockerfile` in the repository root.

* `spark-master`: Spark Master (7077) and Web UI (8080).
* `spark-worker`: scalable with `docker compose up -d --scale spark-worker=N`. 1 core, 1 GB per worker.
* The repository folder is mounted at `/app` in all containers.

Run an experiment on the cluster:
```
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  --conf spark.executor.memory=768m /app/src/distributed/run_experiments.py \
  --split-file /app/data/split_manifest.csv --results-dir /app/results/cluster_2workers
```
Check that it really used the cluster: `spark_master` in the output JSON must be `spark://spark-master:7077`, and the application must appear under "Completed Applications" at http://localhost:8080.
