"""Export scaffold-disjoint train/benchmark/test files for all three outer folds."""

import argparse
from pathlib import Path

from cliffnet.benchmark_splits import write_fold, write_protocol_manifest
from cliffnet.buchwald import RAW_FILE, construct_pairs, load_and_audit, route_records, split_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-file", type=Path, default=RAW_FILE)
    parser.add_argument("--output", type=Path, default=Path("process/benchmark/doyle"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preference-gap", type=float, default=20.0)
    parser.add_argument("--cliff-gap", type=float, default=40.0)
    args = parser.parse_args()

    frame, audit = load_and_audit(args.raw_file)
    records = route_records(frame)
    manifests = []
    for fold in range(3):
        pairs, pair_summary = construct_pairs(frame, gap=args.preference_gap, cliff_gap=args.cliff_gap,
                                              seed=args.seed, fold=fold)
        assignment = split_targets(frame, seed=args.seed, fold=fold)
        manifests.append(write_fold(
            args.output, fold, records, pairs, assignment,
            metadata={"source_commit": audit["source_commit"], "raw_sha256": audit["raw_sha256"],
                      "preference_gap_pp": args.preference_gap, "cliff_gap_pp": args.cliff_gap,
                      "pair_summary": pair_summary},
        ))
    write_protocol_manifest(args.output, manifests)
    print(f"Wrote {len(manifests)} scaffold-disjoint folds to {args.output}")


if __name__ == "__main__":
    main()
