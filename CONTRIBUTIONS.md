# Team Contributions: Fraud Detectors

This table follows `git log` (author names in the commits are shown in the last column). Run `git shortlog -sne --all` to check.

| Member | GitHub | What they did | Main files | Git author(s) in history |
| :--- | :--- | :--- | :--- | :--- |
| Yousef Rizk | `@eng-Yousef-Rizk` | Created the repository and its structure; reviewed and merged pull requests | repository layout, `README.md` skeleton | Yousef Rizk, Yousef Mostafa, eng-Yousef-Rizk |
| Yasseen Kamal | `@yasseenkamal` | Spark Docker cluster (PR #1) and its screenshots; then serial scikit-learn baseline script, shared split, sample and download scripts, correctness test, scalable benchmarks, repository restructure into `src/serial` and `src/distributed`, `run.sh` | `Dockerfile`, `docker-compose.yml`, `docs/screenshots/`, `src/serial/`, `data/*.py`, `tests/test_correctness.py`, `benchmarks/`, `run.sh` | yasseenkamal |
| Yousef M. Aboelenen | n/a | Serial baseline (first version, Colab notebook) | `notebooks/` | to confirm |
| Ibrahim Essam | `@zoseribrahiim` | Chose the extension (imbalance strategies comparison); updated contributions | extension text, `CONTRIBUTIONS.md` edit | Ibrahim Essam Ibrahim Eldesouki Ahmed |
| Yasser A. Gomaa | n/a | Spark MLlib experiments: preprocessing, baseline, class weights, undersampling, metrics, experiment runner | `src/distributed/` (originally `src/`), `docs/experiment_design.md` | Yasser Ahmed |
| Ibrahim Ashraf | `@ibrahim-ashraf597` | Initial README, slides, failure log draft, architecture picture | `README.md`, `docs/slides.pdf`, `docs/FAILURE_LOG.md` (drafts, later replaced with measured content) | ibrahim-ashraf597 |
| Youssef Hany | `@youssef-hany-0` | First version of test and benchmark scripts (PR #2). Its design (Spark local vs Spark cluster) was replaced by the serial-vs-Spark test and the scalable-compose benchmark so that it follows the course rules and the new `src/distributed/` layout | PR #2 commit `6d7446d` | Youssef Hany |

## Notes
* Shares are not given as percentages because the team did not agree on numbers; the git history above is the evidence.
* Final documentation (README, failure log, slides, diagram) was rewritten after the experiments, with an AI assistant's help, from the repository's measured files.
