# Amazon ML Challenge 2026: Business Entity Resolution
## Team Master Strategy & Technical Roadmap

---

## 1. Executive Summary

- **Competition:** Amazon ML Challenge 2026 (Hosted on Unstop)
- **Problem Statement:** Business Entity Resolution across Multi-source Noisy Data
- **Objective:** For every business entity in **Source 1** (reference set), find all matching records from **Source 2** and **Source 3** that refer to the same real-world business entity.
- **Evaluation Metric:** **Macro $F_{0.5}$ Score** across all Source 1 entities:
  $$\text{Macro } F_{0.5} = \frac{1.25 \times \text{Precision} \times \text{Recall}}{0.25 \times \text{Precision} + \text{Recall}}$$
- **Critical Characteristic:** Precision is weighted **2× more heavily than Recall**. False merges (incorrectly linking two different businesses) are penalized severely. Correctly identifying singletons (businesses with no matches) gives a perfect score of **1.0**.

---

## 2. Dataset Overview

### Column Schema
All files are tab-separated (`.tsv`):
1. `entity_id`: Unique identifier (`S1-XXXXX`, `S2-XXXXX`, `S3-XXXXX`).
2. `business_name`: Name of the business (contains legal suffixes, abbreviations, typos, transliterations).
3. `business_address`: Address string (contains abbreviations, landmark references, missing components like PIN/state).
4. `country`: Country label. 
   - **Training Set:** `US` and `India`.
   - **Test Set:** `US`, `India`, and **`France`** (Out-of-Distribution country; pipeline must not hardcode country filters).

### Dataset Scale
| Dataset | Source 1 (Reference) | Source 2 | Source 3 | Ground Truth | Total Records |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | 2,206,821 | 5,034,616 | 5,285,604 | 2,206,821 | **~14.7 Million** |
| **Test** | 1,732,545 | 4,887,274 | 5,082,317 | *Hidden* | **~11.7 Million** |

---

## 3. Two-Tier Submission Requirements

### A. Daily Live Leaderboard (What we submit during the competition)
- File: `output/matching_results.tsv`
- Header: `source1_entity_id\tmatched_entity_ids`
- Example:
  ```tsv
  source1_entity_id	matched_entity_ids
  S1-00001	S2-00047,S3-00812
  S1-00002	
  ```

### B. Final Submission Package (Zip submitted before the deadline)
- File: `<team_name>_submission.zip`
- Required Directory Hierarchy:
  ```text
  <team_name>_submission.zip
  ├── output/
  │   ├── matching_results.tsv        # Final predictions (identical to leaderboard file)
  │   └── candidate_pairs.tsv         # Candidates generated from blocking
  ├── code/
  │   └── business_entity_resolution/
  │       ├── src/                    # Complete, runnable source code
  │       ├── README.md               # End-to-end reproduction instructions
  │       └── requirements.txt        # Pinned dependencies
  └── Documentation_template.md       # Technical methodology report
  ```
- **Validation Script:** Every output must pass `python utils/validate_submission.py` with exit code 0.

---

## 4. End-to-End Technical Architecture

```
Raw Data (S1, S2, S3)
        │
        ▼
[1. Text Normalization]
  • Lowercase, remove special characters
  • Strip legal forms (Pvt Ltd, Inc, LLC, SARL, SAS)
  • Expand address abbreviations (rd -> road, st -> street)
  • Extract 5/6 digit postal codes
        │
        ▼
[2. Blocking & Candidate Generation (Inverted Index)]
  • Partition by Country (US -> US, India -> India, France -> France)
  • Key 1: Exact cleaned name
  • Key 2: Sorted name tokens
  • Key 3: Distinctive high-frequency keyword + postal code
  • Produces: candidate_pairs.tsv (reduces 17T pairs to <15 candidates per S1)
        │
        ▼
[3. Feature Engineering & Similarity Scoring]
  • Name exact match & token Jaccard similarity
  • Levenshtein & Jaro-Winkler string distance
  • Address token overlap & postal code match boolean
        │
        ▼
[4. Precision-Tuned Decision Engine]
  • Optimize threshold specifically for F_0.5
  • Enforce strict confidence threshold to prevent false merges
  • Respect singletons (empty list if confidence < threshold)
        │
        ▼
[5. Output & Validation]
  • Generate matching_results.tsv & candidate_pairs.tsv
  • Validate using utils/validate_submission.py
```

---

## 5. The 5-Stage Roadmap

### Stage 1: End-to-End Baseline (Day 1)
- Set up Google Colab environment with shared Google Drive.
- Execute baseline script to generate valid `matching_results.tsv`.
- Validate using `utils/validate_submission.py`.
- **Milestone:** First active score on the live Unstop leaderboard.

### Stage 2: Offline Validation Benchmark
- Construct an offline validation set from `train_source1.tsv` (100,000 entities) and ground truth.
- Implement the exact Macro $F_{0.5}$ evaluation function locally.
- **Milestone:** Immediate local scoring feedback in 2 minutes without consuming portal submissions.

### Stage 3: High-Recall Candidate Generation (Blocking)
- Blocking determines the upper limit of overall score. If a true match is not in the candidate set, it can never be predicted.
- Implement multi-token indexing, character 3-gram hashing, and phonetic indexing (Soundex/Metaphone) to catch typos.
- **Milestone:** Achieve >95% candidate recall on the validation set.

### Stage 4: Machine Learning Classifier (Precision Optimization)
- Train a Gradient Boosted Decision Tree (LightGBM/CatBoost) on candidate pairs.
- Extract 15+ pairwise similarity features (string distance, phonetic match, token containment, address Jaccard, postal code equality).
- Tune decision threshold on validation set to maximize Macro $F_{0.5}$.
- **Milestone:** Significant rank improvement on the private and public leaderboards.

### Stage 5: Final Packaging & Technical Paper
- Fill out `Documentation_template.md` with problem analysis, blocking strategy, feature engineering, and error analysis.
- Package code under `code/business_entity_resolution/` with clean reproduction scripts.
- **Milestone:** Verified, compliant submission zip ready for top-tier evaluation.

---

## 6. Team Role Allocation (3 Members)

To maximize efficiency and cover all competition requirements:

| Member | Focus Area | Key Responsibilities |
| :--- | :--- | :--- |
| **Member 1 (Leader)** | **Pipeline & Infrastructure** | Manages Google Colab / Drive, handles leaderboard submissions, runs validation script, monitors runtimes and memory efficiency. |
| **Member 2** | **Candidate Generation & EDA** | Analyzes error cases (missed matches), improves text normalization rules (especially for France and India address patterns), tunes blocking keys for maximum recall. |
| **Member 3** | **ML Modeling & Documentation** | Tests feature combinations (Levenshtein, Jaro-Winkler, TF-IDF), tunes LightGBM classification thresholds, drafts the methodology write-up in `Documentation_template.md`. |

---

## 7. How to Run the Pipeline in Google Colab

1. Open [Google Colab](https://colab.research.google.com).
2. Click **Upload notebook** $\rightarrow$ select `Amazon_ML_Challenge_2026_Baseline.ipynb`.
3. In the top menu, select **Runtime** $\rightarrow$ **Run all** (`Ctrl + F9`).
4. When prompted, click **Connect to Google Drive** and grant access.
5. Once complete, the notebook will automatically download `matching_results.tsv` directly to your browser.
6. Upload `matching_results.tsv` to the Unstop competition portal!
