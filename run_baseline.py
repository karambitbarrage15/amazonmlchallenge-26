"""
Amazon ML Challenge 2026: Business Entity Resolution
Standalone Python Baseline Pipeline.

Superseded by Amazon_ML_Challenge_2026_Advanced_ML.ipynb and
code/business_entity_resolution/src/pipeline.py.
"""
import os
import re
import csv
import time
from collections import defaultdict

LEGAL_SUFFIXES = set([
    'pvt', 'ltd', 'limited', 'private', 'corp', 'corporation', 'inc', 'incorporated',
    'llc', 'llp', 'co', 'company', 'enterprises', 'enterprise', 'holdings', 'holding',
    'group', 'industries', 'services', 'solutions', 'technologies', 'tech',
    'sa', 'sas', 'sasu', 'sarl', 'eurl', 'snc', 'gie', 'ets', 'etablissement'
])

ADDR_REPLACEMENTS = {
    r'\brd\b': 'road',
    r'\bst\b': 'street',
    r'\bave\b': 'avenue',
    r'\bblvd\b': 'boulevard',
    r'\bflr?\b': 'floor',
    r'\bapt\b': 'apartment',
    r'\bste\b': 'suite',
    r'\bopp\b': 'opposite',
    r'\bnr\b': 'near',
}

def clean_name(name):
    if not isinstance(name, str) or not name.strip():
        return ""
    name = name.lower().replace('&', ' and ')
    name = re.sub(r'[^a-z0-9\s]', ' ', name)
    tokens = name.split()
    filtered = [t for t in tokens if t not in LEGAL_SUFFIXES]
    return " ".join(filtered if filtered else tokens)

def clean_address(addr):
    if not isinstance(addr, str) or not addr.strip():
        return "", ""
    addr = addr.lower()
    for pattern, repl in ADDR_REPLACEMENTS.items():
        addr = re.sub(pattern, repl, addr)
    pincode_match = re.search(r'\b\d{5,6}\b', addr)
    pincode = pincode_match.group(0) if pincode_match else ""
    addr = re.sub(r'[^a-z0-9\s]', ' ', addr)
    return " ".join(addr.split()), pincode

def jaccard_similarity(s1, s2):
    if not s1 or not s2:
        return 0.0
    set1, set2 = set(s1.split()), set(s2.split())
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)

def is_confident_match(s1_name, s1_addr, s1_pin, tgt_record):
    tgt_name, tgt_addr, tgt_pin = tgt_record
    name_exact = (s1_name == tgt_name)
    name_sim = 1.0 if name_exact else jaccard_similarity(s1_name, tgt_name)
    addr_sim = jaccard_similarity(s1_addr, tgt_addr)
    pin_match = bool(s1_pin and tgt_pin and (s1_pin == tgt_pin))

    if name_exact and (pin_match or addr_sim >= 0.20):
        return True
    if name_exact and addr_sim >= 0.15:
        return True
    if name_sim >= 0.85 and pin_match:
        return True
    if name_sim >= 0.80 and addr_sim >= 0.30:
        return True
    return False

def run_pipeline(data_dir="student_resource", output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    matching_out = os.path.join(output_dir, "matching_results.tsv")
    candidate_out = os.path.join(output_dir, "candidate_pairs.tsv")

    print("[1/3] Building Inverted Index for Test Target Sources (S2 + S3)...")
    exact_index = defaultdict(lambda: defaultdict(list))
    token_index = defaultdict(lambda: defaultdict(list))
    record_store = {}

    target_files = [
        os.path.join(data_dir, "dataset/test/test_source2.tsv"),
        os.path.join(data_dir, "dataset/test/test_source3.tsv"),
    ]

    t0 = time.time()
    total_loaded = 0
    for path in target_files:
        print(f"Reading {path}...")
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                eid = row["entity_id"]
                country = row.get("country", "").strip().upper()
                c_name = clean_name(row.get("business_name", ""))
                c_addr, pin = clean_address(row.get("business_address", ""))
                record_store[eid] = (c_name, c_addr, pin)

                if c_name:
                    exact_index[country][c_name].append(eid)
                    tokens = tuple(sorted(set(c_name.split())))
                    if len(tokens) > 1:
                        token_index[country][tokens].append(eid)

                total_loaded += 1
                if total_loaded % 2000000 == 0:
                    print(f"  Loaded {total_loaded:,} target records in {time.time()-t0:.1f}s")

    print(f"Index built for {total_loaded:,} target entities in {time.time()-t0:.1f}s")

    print("\n[2/3] Performing Inference on Test Source 1...")
    s1_path = os.path.join(data_dir, "dataset/test/test_source1.tsv")
    total_s1 = 0
    matched_s1 = 0

    t1 = time.time()
    with open(s1_path, "r", encoding="utf-8", errors="ignore") as f_in, \
         open(matching_out, "w", encoding="utf-8") as f_match, \
         open(candidate_out, "w", encoding="utf-8") as f_cand:

        f_match.write("source1_entity_id\tmatched_entity_ids\n")
        f_cand.write("source1_entity_id\tcandidate_entity_ids\n")

        reader = csv.DictReader(f_in, delimiter="\t")
        for row in reader:
            s1_id = row["entity_id"]
            country = row.get("country", "").strip().upper()
            s1_name = clean_name(row.get("business_name", ""))
            s1_addr, s1_pin = clean_address(row.get("business_address", ""))

            candidates = set()
            if s1_name:
                if s1_name in exact_index[country]:
                    candidates.update(exact_index[country][s1_name][:15])
                tokens = tuple(sorted(set(s1_name.split())))
                if len(tokens) > 1 and tokens in token_index[country]:
                    candidates.update(token_index[country][tokens][:15])

            matches = []
            for cand_id in candidates:
                cand_rec = record_store.get(cand_id)
                if cand_rec and is_confident_match(s1_name, s1_addr, s1_pin, cand_rec):
                    matches.append(cand_id)

            cand_str = ",".join(sorted(candidates))
            match_str = ",".join(sorted(matches))

            f_cand.write(f"{s1_id}\t{cand_str}\n")
            f_match.write(f"{s1_id}\t{match_str}\n")

            total_s1 += 1
            if matches:
                matched_s1 += 1

            if total_s1 % 200000 == 0:
                print(f"  Processed {total_s1:,} entities ({matched_s1:,} with matches) in {time.time()-t1:.1f}s")

    print(f"\n[3/3] Inference complete! Processed all {total_s1:,} test entities.")
    print(f"Generated:")
    print(f"  - {matching_out} ({matched_s1:,} entities with matches)")
    print(f"  - {candidate_out}")

if __name__ == "__main__":
    run_pipeline()
