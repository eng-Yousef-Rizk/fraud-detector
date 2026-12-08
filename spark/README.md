# Spark

This directory holds Spark-specific setup notes and, later, job submission
scripts or cluster configuration. The baseline runs locally through PySpark;
no cluster is required.

## Local environment

- Spark 4.x (installed through `pyspark` in `requirements.txt`)
- Java 17 or 21
- Python 3.11+
- `JAVA_HOME` pointing at the JDK installation

Verify the environment:

```bash
python -c "import pyspark; print(pyspark.__version__)"
```

## Running the notebook locally

The notebook creates a `local[*]` session. Start Jupyter from the repository
root so the relative imports and `data/creditcard.csv` resolve:

```bash
jupyter lab notebooks/baseline_experiment.ipynb
```

If the dataset is large for your machine, lower the driver memory in the
notebook's `SparkSession.builder` call.

## Running as a job

The modules under `src/` can be imported by a script and submitted with
`spark-submit`. A future entry point should follow this shape:

```bash
spark-submit \
  --master local[*] \
  --driver-memory 4g \
  path/to/job.py
```

Do not commit local Spark artifacts (`spark-warehouse/`, `metastore_db/`,
`derby.log`); they are already ignored by Git.

## Windows note

Spark on Windows needs Hadoop's `winutils.exe` and a valid `HADOOP_HOME` for
some operations. If Spark fails at startup with a `winutils` or
`NullPointerException` error, install a matching Hadoop Windows binary, set
`HADOOP_HOME`, and add `%HADOOP_HOME%\bin` to `PATH`. Alternatively, run the
notebook inside WSL2 or a Linux container.

## Future work

- `spark-submit` entry point for batch experiments
- Cluster configuration for larger resampling experiments
- Shared Spark session helper for tests
