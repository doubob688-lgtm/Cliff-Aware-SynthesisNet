"""Leakage-safe materialization of training, benchmark, and test partitions."""

import json
from pathlib import Path


INTERNAL_TO_EXPORT = {"train": "train", "validation": "benchmark", "test": "test"}


def _ids(rows, key):
    values = [row[key] for row in rows]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {key} values")
    return set(values)


def partition_records_and_pairs(records, pairs, target_split):
    """Partition complete observations and pairs without crossing target groups.

    ``target_split`` uses the model-facing train/validation/test names. Exported
    folders use train/benchmark/test so benchmark data is clearly distinguished
    from the final untouched test partition.
    """
    records = list(records)
    pairs = list(pairs)
    record_ids = _ids(records, "reaction_id")
    if set(target_split.values()) != set(INTERNAL_TO_EXPORT):
        raise ValueError("Expected nonempty train, validation, and test target groups")

    record_split = {}
    partitions = {name: {"records": [], "pairs": []} for name in INTERNAL_TO_EXPORT.values()}
    for record in records:
        target = record.get("target")
        if target not in target_split:
            raise ValueError(f"No split assignment for target {target!r}")
        internal = target_split[target]
        if internal not in INTERNAL_TO_EXPORT:
            raise ValueError(f"Invalid split name {internal!r}")
        exported = INTERNAL_TO_EXPORT[internal]
        record_split[record["reaction_id"]] = exported
        partitions[exported]["records"].append(record)

    seen_pairs = set()
    for pair in pairs:
        a, b = pair["tree_A"], pair["tree_B"]
        if a not in record_ids or b not in record_ids:
            raise ValueError("Pair references an unknown reaction record")
        if a == b:
            raise ValueError("Preference pair cannot compare a record with itself")
        unordered = tuple(sorted((a, b)))
        if unordered in seen_pairs:
            raise ValueError("Duplicate or reversed preference pair")
        seen_pairs.add(unordered)
        if record_split[a] != record_split[b]:
            raise ValueError("Preference pair crosses split boundaries")
        target = pair.get("target_context", {}).get("target")
        expected = INTERNAL_TO_EXPORT[target_split[target]] if target in target_split else None
        if expected != record_split[a]:
            raise ValueError("Pair target assignment disagrees with its observations")
        declared = pair.get("split")
        if declared is not None and INTERNAL_TO_EXPORT.get(declared) != expected:
            raise ValueError("Pair carries a stale or incorrect split label")
        exported_pair = dict(pair)
        # Preserve the model-facing validation name so existing training code can
        # concatenate the three files without a compatibility rewrite. The folder
        # and explicit partition field use the clearer benchmark name.
        exported_pair["split"] = target_split[target]
        exported_pair["partition"] = expected
        partitions[expected]["pairs"].append(exported_pair)

    memberships = {name: {r["reaction_id"] for r in content["records"]}
                   for name, content in partitions.items()}
    for left, right in (("train", "benchmark"), ("train", "test"), ("benchmark", "test")):
        if memberships[left] & memberships[right]:
            raise AssertionError(f"Observation leakage between {left} and {right}")
    return partitions


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def write_fold(output_dir, fold, records, pairs, target_split, metadata=None):
    """Write one scaffold-disjoint fold and a machine-readable contract."""
    output_dir = Path(output_dir)
    fold_dir = output_dir / f"fold_{fold}"
    partitions = partition_records_and_pairs(records, pairs, target_split)
    counts = {}
    for name, content in partitions.items():
        destination = fold_dir / name
        destination.mkdir(parents=True, exist_ok=True)
        _write_jsonl(destination / "reactions.jsonl", content["records"])
        _write_jsonl(destination / "pairs.jsonl", content["pairs"])
        counts[name] = {"records": len(content["records"]), "pairs": len(content["pairs"]),
                        "targets": sorted({r["target"] for r in content["records"]})}
    manifest = {
        "fold": fold,
        "partition_names": {"training": "train", "model_selection_benchmark": "benchmark",
                            "final_testing": "test"},
        "internal_name_mapping": INTERNAL_TO_EXPORT,
        "pair_fields": {"split": "model-facing train/validation/test",
                        "partition": "export-facing train/benchmark/test"},
        "grouping_rule": "complete target families grouped by product Bemis-Murcko scaffold",
        "leakage_contract": ["no shared target", "no shared product scaffold", "no shared observation",
                             "no preference pair crossing partitions"],
        "counts": counts,
        "target_split": {target: INTERNAL_TO_EXPORT[name] for target, name in target_split.items()},
        "labels": "binary pairwise preferences only; numerical yields are not exported",
        "metadata": metadata or {},
    }
    fold_dir.mkdir(parents=True, exist_ok=True)
    (fold_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def write_protocol_manifest(output_dir, folds):
    """Describe which of the proposed three benchmark levels are actually valid."""
    payload = {
        "partitions": ["train", "benchmark", "test"],
        "folds": folds,
        "benchmark_levels": {
            "1_single_step_condition_ranking": {
                "status": "available",
                "source": "Dreher-Doyle Buchwald-Hartwig HTE",
                "unit": "one experimentally observed coupling reaction",
            },
            "2_controlled_multistep_one_supervised_coupling": {
                "status": "not_materialized",
                "reason": "No experimentally grounded upstream/downstream route contexts are present",
                "required_grouping": "keep every route variant sharing the Doyle anchor and final-product scaffold together",
            },
            "3_true_multistep_route_benchmark": {
                "status": "not_materialized",
                "reason": "No complete multistep experimental routes with step conditions/outcomes are present",
                "required_grouping": "final-product scaffold plus route family; all steps and alternatives remain in one partition",
            },
        },
        "scientific_boundary": "Levels 2 and 3 must not be synthesized from Enamine catalog entries or unlabeled templates",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "protocol.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
