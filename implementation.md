# Feature engineering notes

For the blocking teammate. This is what changed after we took the notebook that scored **0.87** and started feature work.

Notebook: `Amazon_ML_Challenge_2026_Advanced_ML.ipynb`  
Pipeline: `code/business_entity_resolution/src/pipeline.py`  
Old model, untouched: `MyDrive/er_scorer.pkl` (22 features, the 0.87 run)  
New model, after a retrain: `MyDrive/er_scorer_token.pkl`

## What blocking still owns

Every feature below is computed only on pairs the blocker already returned. If `candidate_pairs` is empty for a Source 1 business, these columns are never calculated and that business stays a miss. Feature work cannot raise the score on those rows. That is the blocking ceiling.

The current blocker, unchanged by this work:

- Country partition (`US`, `INDIA`, `FRANCE` are separate)
- Exact sorted name, name tokens, address tokens, a 12-character name skeleton, a 5-character prefix of the longest name token, and the postal code
- A key that matches too many businesses is dropped
- At most 40 candidates per Source 1 entity are passed to the model

## What we added

Four columns, all appended after the original 22. Each one is **0** on a normal pair. Each one is **1** (or a fraction) only for a specific pattern. Short words are ignored so `store` / `stone` cannot create a match.

| Column | Turns on when | Stays 0 when |
|---|---|---|
| `token_edit1_frac` | A name word of 6+ letters is one insert, delete, or substitution from the other name (`fisheries` / `fisheres`) | The words are identical, or either word is shorter than 6 |
| `initialism_match` | One name is a single token of 2–6 letters and those letters are exactly the initials of the other name (`ibm` / `international business machines`) | The initials are only a prefix (`ab` vs `alpha beta gamma`) |
| `addr_edit1_frac` | Same one-edit rule, on address words of 6+ letters (`westchester` / `westcheter`) | Exact street overlap, which `addr_jaccard` already has, or a short word |
| `long_id_match` | Both records contain the same digit string of length 8 or more (a phone or registration number in the name or the address) | Postal codes. Those are 5 or 6 digits and are not used here |

`long_id_match` is read from the raw text. The name and address cleaners drop long numbers before the other features see them, so this column is stored separately.

## What we did not add

These were considered and left out because they can lower a precision-heavy F0.5:

- A “different English names” reject flag
- A “only the city overlaps” reject flag
- More Soundex or Metaphone columns. One Soundex column was already in the 0.87 model
- A full-corpus TF-IDF matrix
- A neural embedding for Hindi versus English names

## Score

The 0.87 file is still `er_scorer.pkl`. These four columns are not in that file.

After a retrain, a gain of about **0.005 to 0.02** is the realistic range. It can also stay flat. It will not move 0.87 into the mid-0.9s. Rows with an empty candidate list do not move at all.

## How to run the new model

1. Upload the notebook to Colab.
2. Run the Drive cell and the cells that write the code files.
3. Run the cap cell once. Wait for `reset and capped once`. Do not run it again.
4. Run the fit cell. `RETRAIN` is `True`. It saves `MyDrive/er_scorer_token.pkl` and prints the cutoff.
5. Run the score cell. It loads that new file and uses the printed cutoff. It does not force 0.45.
6. Run the zip cell after `Wrote predictions`.

The fit cell has to run. A 22-column model cannot read 26 columns.

## Column order

Train and test both call `features()`. The new columns are last:

```
..., soundex_match, token_edit1_frac, initialism_match, addr_edit1_frac, long_id_match
```
