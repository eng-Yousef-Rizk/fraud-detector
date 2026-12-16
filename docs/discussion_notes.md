# Discussion preparation

## Why is accuracy a misleading metric here?
Our test set has 56,962 transactions and only 98 frauds (0.17%). Predicting "legitimate" for every row would be right 56,864 times, which is 99.83% accuracy, while catching 0 frauds.
Our own results show accuracy ranking the models backwards:

| Model | Accuracy | Frauds caught (of 98) |
| :--- | :---: | :---: |
| No handling | 99.92% | 64 |
| Class weights | 97.56% | 90 |
| Undersampling | 95.44% | 90 |

The model with the best accuracy catches the fewest frauds. Precision and recall on the fraud class describe what we care about.

## What did you lose when you increased recall?
Precision. Going from no handling to class weights raised recall from 0.65 to 0.92 (26 more frauds caught) but false positives went from 13 to 1,381, so precision fell from 0.83 to 0.06. About 15 of every 16 alerts are false. Undersampling is similar: recall 0.92 but 2,587 false positives (precision 0.03). We also lost overall accuracy (99.92% to 95.4% for undersampling).
Undersampling also threw away 99.8% of the legitimate training rows (227,451 down to 394). It trains faster (5.1 s vs 14.5 s) but its predicted probabilities are too high, because the training data was 50% fraud while real data is 0.17% fraud. The Dal Pozzolo correction (beta = 394 / 227,451 = 0.001732) fixes this: precision rose from about 0.03 to about 0.29 with recall about 0.86 in our run, a more useful trade-off.

## Paper 1: Dal Pozzolo et al., Calibrating Probability with Undersampling for Unbalanced Classification (IEEE SSCI 2015)
* Undersampling the majority class changes the class balance of the training set, so the predicted probabilities no longer match real-world probabilities (they are biased upward for the minority class).
* With sampling rate beta (probability that a majority sample is kept), the corrected probability is p = beta * p_s / (beta * p_s - p_s + 1), where p_s is the probability from the undersampled model.
* We used it in `src/distributed/models/undersampling.py`, with beta equal to the fraction of legitimate rows we kept.

## Paper 2: Meng et al., MLlib: Machine Learning in Apache Spark (JMLR 2016)
* MLlib is Spark's distributed machine learning library: algorithms are written on top of Spark's data-parallel operations, so data stays partitioned across workers.
* Iterative algorithms (like the L-BFGS optimiser we use for logistic regression) benefit from keeping the data in memory between iterations; each iteration computes gradients per partition and aggregates them at the driver.
* ML Pipelines let you chain feature steps and a model, which is how our `VectorAssembler -> StandardScaler -> LogisticRegression` is built.

## Likely questions about our own work
* *Did Spark speed it up?* No. 2 workers: 1.04x, 4 workers: 0.63x. Workers share one machine, the data is small. We say so in the README.
* *Why does the test have tolerances?* Different optimisers (sklearn vs Spark L-BFGS) and a different random subset for undersampling. Baseline and class weights matched to 4 decimals on the sample; undersampling differed by about 0.01.
* *Is it really on the cluster?* Output JSON says `spark://spark-master:7077`; UI lists the applications and executors on different worker IPs.
* *What did not work?* See FAILURE_LOG (local-mode mistake, memory, `/tmp` split file).
