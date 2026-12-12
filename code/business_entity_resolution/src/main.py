"""Run the entity-resolution pipeline from a folder that contains dataset/train and dataset/test."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import load_scorer, predict_test, save_scorer, train_and_calibrate


def main():
    parser = argparse.ArgumentParser(description="Business entity resolution")
    parser.add_argument("--data", default="dataset", help="Folder that contains train/ and test/")
    parser.add_argument("--mode", choices=["train", "predict", "all"], default="all")
    parser.add_argument("--model", default="er_scorer.pkl")
    parser.add_argument("--out", default="output")
    parser.add_argument("--sample-size", type=int, default=20000)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    train = os.path.join(args.data, "train")
    test = os.path.join(args.data, "test")

    if args.mode in ("train", "all"):
        scorer, stats = train_and_calibrate(
            os.path.join(train, "train_source1.tsv"),
            os.path.join(train, "train_source2.tsv"),
            os.path.join(train, "train_source3.tsv"),
            os.path.join(train, "train_ground_truth.tsv"),
            sample_size=args.sample_size,
            shard_dir=os.path.join(args.out, "_shards_train"),
        )
        save_scorer(scorer, args.model)
        print(stats)
    else:
        scorer = load_scorer(args.model)

    if args.mode in ("predict", "all"):
        predict_test(
            os.path.join(test, "test_source1.tsv"),
            os.path.join(test, "test_source2.tsv"),
            os.path.join(test, "test_source3.tsv"),
            scorer,
            os.path.join(args.out, "matching_results.tsv"),
            os.path.join(args.out, "candidate_pairs.tsv"),
            shard_dir=os.path.join(args.out, "_shards_test"),
        )


if __name__ == "__main__":
    main()
