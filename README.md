# Amazon ML Challenge 2026 — Business Entity Resolution

Solution repository for the **Amazon ML Challenge 2026 (Business Entity Resolution)** task: matching deduplicated Source 1 business records against Source 2 and Source 3 records across countries and scripts, evaluated by **macro F0.5** per Source 1 entity.

## Repository Structure

```text
.
├── code/
│   └── business_entity_resolution/
│       ├── src/
│       │   ├── __init__.py
│       │   ├── main.py              # CLI entrypoint (train / predict / all)
│       │   └── pipeline.py          # Country-partitioned blocker, 26-feature scorer & calibration
│       ├── README.md                # Package-level run instructions
│       └── requirements.txt         # Core Python dependencies
├── student_resource/
│   ├── README.md                    # Official challenge instructions
│   ├── Documentation_template.md    # Challenge documentation template
│   └── utils/
│       └── validate_submission.py   # Submission format & schema validator
├── Amazon_ML_Challenge_2026_Advanced_ML.ipynb  # Colab training, evaluation & packaging notebook
├── Amazon_ML_Challenge_2026_Baseline.ipynb     # Initial baseline notebook
├── run_baseline.py                  # Early standalone rule-based baseline (superseded by src/pipeline.py)
├── package_submission.py            # Validates and builds <team_name>_submission.zip
├── Documentation_template.md        # Methodology & error analysis write-up
├── implementation.md                # Feature engineering notes (22 -> 26 features)
└── TEAM_ROADMAP_AND_STRATEGY.md     # Team strategy and workflow notes
```

> **Note:** Raw datasets (`student_resource/dataset/`), `.zip` archives, trained `.pkl` models, and generated TSV outputs (`output/`) are excluded via `.gitignore` due to GitHub's 100 MB file size limit.

## Approach Overview

1. **Country-Aware Normalization**
   - Accent folding, domain/website handling, and legal-suffix removal (`Ltd`, `LLC`, `Inc`, `Pvt`, `SARL`, `SAS`, `EURL`, etc.) while keeping business-identifying terms (`services`, `industries`, `group`, `solutions`).
   - Country-agnostic address cleaning and postal-code extraction (last 5-digit group for US/France or last 6-digit group for India, avoiding leading US house numbers).

2. **Sharded Country-Partitioned Blocking**
   - Records are partitioned by country and sharded to disk to stay within Colab memory limits.
   - Inverted-index keys include sorted name-token signatures, 3+ char name tokens, 4+ char non-generic address tokens, a 12-char name skeleton (for website/domain matches), a 5-char prefix of the longest name token, and postal codes.
   - High-frequency keys exceeding the posting-list cap are dropped; at most **40 candidates** per Source 1 entity are passed to the scorer (`candidate_pairs.tsv`).

3. **Pairwise Scoring & Macro F0.5 Calibration**
   - `code/business_entity_resolution/src/pipeline.py` computes **26 features** (the base 22 lexical, RapidFuzz Jaro-Winkler/ratio, address, postal, house-number, non-Latin, domain-coverage, Soundex, and interaction features, plus 4 targeted features documented in `implementation.md`: `token_edit1_frac`, `initialism_match`, `addr_edit1_frac`, and `long_id_match`).
   - Compares a rule-based scorer, L2 Logistic Regression, and **LightGBM**, selecting the model and decision threshold on a validation split by **macro F0.5** per Source 1 entity before reporting on the held-out test slice (`REPORT macro F0.5`).

## Quickstart

### 1. Install Dependencies

```bash
pip install -r code/business_entity_resolution/requirements.txt
```

Core packages (`code/business_entity_resolution/requirements.txt`):
- `numpy==2.5.3`
- `scikit-learn==1.9.0`
- `lightgbm==4.7.0`
- `rapidfuzz==3.14.6`

### 2. Place Dataset Files

Extract the challenge dataset into `student_resource/dataset/` so the layout matches:

```text
student_resource/dataset/
├── train/
│   ├── train_source1.tsv
│   ├── train_source2.tsv
│   ├── train_source3.tsv
│   └── train_ground_truth.tsv
└── test/
    ├── test_source1.tsv
    ├── test_source2.tsv
    └── test_source3.tsv
```

### 3. Train, Calibrate, and Predict

Run the full pipeline (`train` + `predict`) from the repository root:

```bash
python code/business_entity_resolution/src/main.py \
  --data student_resource/dataset \
  --out output \
  --model er_scorer.pkl \
  --sample-size 20000 \
  --mode all
```

Available `--mode` options:
- `all` (default): train/calibrate on `--sample-size` Source 1 entities, save `--model`, and generate `output/matching_results.tsv` and `output/candidate_pairs.tsv`.
- `train`: fit and save the scorer model only.
- `predict`: load `--model` and score the test set.

Alternatively, run `Amazon_ML_Challenge_2026_Advanced_ML.ipynb` in Google Colab.

### 4. Validate and Package Submission

Validate the generated TSVs using the official validator:

```bash
python student_resource/utils/validate_submission.py \
  --matching output/matching_results.tsv \
  --candidate output/candidate_pairs.tsv \
  --test-dir student_resource/dataset/test
```

Build the submission archive (`<team_name>_submission.zip`) with `package_submission.py`:

```bash
python package_submission.py --team-name Tensor_Titans --output-dir output
```
