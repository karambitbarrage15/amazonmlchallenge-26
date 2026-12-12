# ML Challenge 2026: Business Entity Resolution

**Team Name:** [Your Team Name]
**Team Members:** [Team Leader, Member 2, Member 3]
**Submission Date:** September 2026

## 1. Executive Summary

Source 1 is a deduplicated reference. For each of its entities we return every Source 2 and Source 3 record of the same real business, or an empty list when there is no match. The leaderboard score is macro F0.5, averaged per Source 1 entity.

Two measurements on the training labels changed the design. Only 5.6% of Source 1 entities are singletons (123,247 of 2,206,821), so an empty prediction scores 0 on the other 94.4%. After legal-suffix cleanup, only about 43% of true pairs share the same name tokens. The remaining true pairs are mostly the same address in another script (Devanagari, Kannada, Tamil versus English), a website string such as `starfisheries.com`, or the same street with `Ln`/`Lane`, `DE`/`Delaware`, and reordered components.

## 2. Methodology

Normalization is country-aware and does not drop unknown countries. France is handled by the same code path as the US and India: accent folding, French legal forms (`SARL`, `SAS`, `EURL`, `SASU`), and boulevard/avenue expansion. The postal code is the last 5-digit group (US, France) or the last 6-digit group, including `600 018` written with a space (India). The first long number on a US line is often the house number, so it is not used as the postal code.

Legal-form tokens are removed (`Ltd`, `LLC`, `Inc`, `Pvt`, `SARL`, and similar). Words that identify the business — `services`, `industries`, `group`, `solutions` — are kept.

No external geocoder, business registry, or web lookup is used.

## 3. Candidate Generation (Blocking)

Records are partitioned by the raw country string. A query only looks inside its own country, which also gives France its own block without a hardcoded country list.

Inside a country the index stores capped posting lists:

- sorted name-token signature (word order does not matter)
- each name token of length 3 or more
- each address token of length 4 or more, excluding generic street and city words
- a 12-character skeleton of the name in original order, which ties `Wilmington Asset Building` to `wilmingtonassetbuilding.com`
- a 5-character prefix of the longest name token, for small typos
- the postal code, when one exists

A key that exceeds its cap is deleted. Keeping an arbitrary first 40 rows of a common key such as `mumbai` or `store` creates false merges. A true duplicate of a distinctive business still shares a rare token or the exact name, and those keys stay under the cap.

Each Source 1 entity keeps at most 40 candidates, ranked by how many of these keys fired. `candidate_pairs.tsv` is exactly that list. The model never sees a pair outside it.

On a 1,800-entity draw whose true matches were placed into an index with 30,000 random non-matches, exact-name blocking recall was 0.505 and this blocker recall was 0.970. The full-country run prints its own blocking recall; that is the recall ceiling for the submission.

Indexing is one country at a time. Source 2 and Source 3 are sharded to disk, one shard is loaded, candidates are scored, and the shard is released. That is what keeps the job inside Colab's memory.

## 4. Matching Model

Every candidate gets 22 features: token Jaccard and containment, Jaro-Winkler and indel ratio (RapidFuzz), exact name, domain-token coverage, a non-Latin flag, address Jaccard and character Dice, house-number match and conflict, postal match and conflict, count of shared distinctive address tokens, length ratio, three interactions (address × non-Latin, address × domain coverage, name × address), and Soundex equality of the longest name token.

Soundex is a feature, not a blocking key. As a key it would glue every similar-sounding surname into one giant block.

A full-corpus TF-IDF matrix of 10 million names does not fit in 13GB. Character Dice and token coverage are computed only on the 40 candidates, which is the same comparison the matrix would have made.

Three scorers are fit on 60% of a 20,000-entity Source 1 sample:

- a fixed high-precision rule list
- L2 logistic regression
- LightGBM

The decision threshold is chosen by macro F0.5 on a 20% validation slice. Pair-level F1 is not used, because an entity with four true matches and an empty prediction must score 0, and a singleton with any prediction must score 0. The remaining 20% is scored once, after the choice is frozen, and printed as `REPORT macro F0.5`.

On the easier 30,000-distractor sample, LightGBM won (report macro F0.5 0.968 at threshold 0.775) over logistic regression (0.958) and the rules (0.925). The full run can pick a different model. Whatever it prints as selected is what scores the test set.

## 5. Results and Error Analysis

The report number from the Colab log is the offline estimate of the leaderboard score. It is lower than the 0.968 sample figure, because the full index contains many more near-miss businesses on the same street.

Errors that remain:

- A short address such as `Door No 3, Mumbai` shares only generic tokens, so the true record is not retrieved.
- Two different Latin names at the same specific address can still be confused. The non-Latin flag and the domain-coverage feature are what separate transliteration and website matches from those collisions.
- France does not appear in training. The model has no country one-hot, so an unseen country label does not create an unknown category. French forms are handled in normalization.

## 6. Conclusion

Blocking recall is the ceiling. Exact cleaned names only cover about half of the true pairs, and almost every Source 1 entity has at least one true match, so the matcher has to return those links when the address or the domain agrees and has to stay silent when only a city or a legal form overlaps. The submitted files are the output of that calibrated model.
