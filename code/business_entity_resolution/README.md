# Business Entity Resolution

Reproduce the two submission files from the provided train and test TSVs.

```bash
pip install -r requirements.txt
python src/main.py --data /path/to/dataset --out /path/to/output --sample-size 20000
```

`--data` is the folder that contains `train/` and `test/`. `--mode train` only fits the model. `--mode predict` scores the test set from `--model` (default `er_scorer.pkl`).

The log line `REPORT macro F0.5` is the offline score on Source 1 entities that were not used to fit the model or to choose the threshold.

Check the files before upload:

```bash
python utils/validate_submission.py \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir dataset/test
```

`matching_results.tsv` is the leaderboard file. `candidate_pairs.tsv` is the candidate list the model scored.
