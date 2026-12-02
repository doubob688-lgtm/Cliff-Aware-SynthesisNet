"""Train the single-step chemistry-condition interaction ranker."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cliffnet.conditions import ConditionEncoder
from cliffnet.interaction import train_interaction_ranker


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def load_fold(fold_dir):
    records, pairs = [], {}
    for name in ("train", "benchmark", "test"):
        directory = Path(fold_dir) / name
        records.extend(read_jsonl(directory / "reactions.jsonl"))
        pairs[name] = read_jsonl(directory / "pairs.jsonl")
    if len({r["reaction_id"] for r in records}) != len(records):
        raise ValueError("Observation appears in more than one partition")
    return records, pairs


def expand_frozen_tree_features(records, baseline_dir):
    baseline_dir = Path(baseline_dir)
    cache = np.load(baseline_dir / "z_tree.npy", allow_pickle=False)
    summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    route_index = summary["route_index"]
    missing = [r["reaction_id"] for r in records if r["reaction_id"] not in route_index]
    if missing:
        raise ValueError(f"Frozen tree cache misses {len(missing)} benchmark observations")
    features = cache[[route_index[r["reaction_id"]] for r in records]].astype(np.float32, copy=False)
    if features.ndim != 2 or features.shape[1] != 1200 or not np.isfinite(features).all():
        raise ValueError("Expected finite 1200-dimensional frozen SynthesisNet features")
    return features


def normalize_features(records, pair_splits, tree, condition):
    index = {r["reaction_id"]: i for i, r in enumerate(records)}
    train_ids = {p[key] for p in pair_splits["train"] for key in ("tree_A", "tree_B")}
    train_rows = sorted(index[reaction_id] for reaction_id in train_ids)
    tree_mean = tree[train_rows].mean(0)
    tree_scale = tree[train_rows].std(0).clip(1e-3)
    condition_mean = condition[train_rows].mean(0)
    condition_scale = condition[train_rows].std(0).clip(1e-3)
    normalization = {"tree_mean": tree_mean, "tree_scale": tree_scale,
                     "condition_mean": condition_mean, "condition_scale": condition_scale}
    return ((tree - tree_mean) / tree_scale, (condition - condition_mean) / condition_scale,
            index, normalization)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    records, pair_splits = load_fold(args.fold_dir)
    tree = expand_frozen_tree_features(records, args.baseline_dir)
    train_ids = {p[key] for p in pair_splits["train"] for key in ("tree_A", "tree_B")}
    condition_encoder = ConditionEncoder.fit(
        r["conditions"] for r in records if r["reaction_id"] in train_ids)
    condition = condition_encoder.transform([r["conditions"] for r in records])
    tree, condition, observation_index, normalization = normalize_features(
        records, pair_splits, tree, condition)
    model, report = train_interaction_ranker(
        tree, condition, observation_index, pair_splits, epochs=args.epochs,
        hidden_width=args.hidden_width, dropout=args.dropout,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay, seed=args.seed)

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "tree_width": int(tree.shape[1]), "condition_width": int(condition.shape[1]),
        "hidden_width": args.hidden_width, "dropout": args.dropout,
        "condition_encoder": condition_encoder.metadata(),
        "normalization": {key: torch.as_tensor(value) for key, value in normalization.items()},
        "protocol": "pairwise Bradley-Terry interaction ranker; frozen SynthesisNet features",
        "seed": args.seed,
    }, args.output / "model.pt")
    summary = {**report, "fold_dir": str(args.fold_dir), "baseline_dir": str(args.baseline_dir),
               "architecture": "MLP([tree, condition, tree*condition])", "encoder_frozen": True,
               "hyperparameters": {"epochs": args.epochs, "hidden_width": args.hidden_width,
                                     "dropout": args.dropout, "learning_rate": args.learning_rate,
                                     "weight_decay": args.weight_decay, "seed": args.seed}}
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "best_epoch": report["best_epoch"],
                      "test": report["metrics"]["test"]}, sort_keys=True))


if __name__ == "__main__":
    main()
