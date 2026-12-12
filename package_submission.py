"""
Build the Unstop zip in the required layout:

<team_name>_submission.zip
├── output/
│   ├── matching_results.tsv
│   └── candidate_pairs.tsv
├── code/
│   └── business_entity_resolution/
│       ├── src/
│       ├── README.md
│       └── requirements.txt
└── Documentation_template.md
"""

import os
import sys
import zipfile
import argparse
import subprocess

# Disk path -> path inside the zip. Nothing else is included.
MEMBERS = [
    ("output/matching_results.tsv", "output/matching_results.tsv"),
    ("output/candidate_pairs.tsv", "output/candidate_pairs.tsv"),
    ("code/business_entity_resolution/src/__init__.py", "code/business_entity_resolution/src/__init__.py"),
    ("code/business_entity_resolution/src/main.py", "code/business_entity_resolution/src/main.py"),
    ("code/business_entity_resolution/src/pipeline.py", "code/business_entity_resolution/src/pipeline.py"),
    ("code/business_entity_resolution/README.md", "code/business_entity_resolution/README.md"),
    ("code/business_entity_resolution/requirements.txt", "code/business_entity_resolution/requirements.txt"),
    ("Documentation_template.md", "Documentation_template.md"),
]


def package_submission(team_name="my_team", output_dir="output", test_dir="student_resource/dataset/test"):
    matching_tsv = os.path.join(output_dir, "matching_results.tsv")
    candidate_tsv = os.path.join(output_dir, "candidate_pairs.tsv")
    members = [(matching_tsv, "output/matching_results.tsv"), (candidate_tsv, "output/candidate_pairs.tsv")]
    members += [(src, arc) for src, arc in MEMBERS if not arc.startswith("output/")]

    missing = [src for src, _arc in members if not os.path.isfile(src)]
    if missing:
        print("[ERROR] These files must exist before the zip can be built:")
        for path in missing:
            print(f"  - {path}")
        return False

    validator_path = "student_resource/utils/validate_submission.py"
    if os.path.isfile(validator_path):
        print("Running the official validator")
        ret = subprocess.call([
            sys.executable, validator_path,
            "--matching", matching_tsv,
            "--candidate", candidate_tsv,
            "--test-dir", test_dir,
        ])
        if ret != 0:
            print("[ERROR] Validator failed. The zip was not created.")
            return False

    zip_filename = f"{team_name}_submission.zip"
    with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED) as zipf:
        for src, arc in members:
            zipf.write(src, arcname=arc.replace("\\", "/"))

    print(f"\n{zip_filename}")
    with zipfile.ZipFile(zip_filename, "r") as zipf:
        for name in zipf.namelist():
            print(f"  {name}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package the Unstop submission zip")
    parser.add_argument("--team-name", default="my_team", help="Team name, no spaces")
    parser.add_argument("--output-dir", default="output", help="Folder with the two TSV files")
    args = parser.parse_args()
    ok = package_submission(args.team_name, args.output_dir)
    sys.exit(0 if ok else 1)
