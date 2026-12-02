import json
import tempfile
import unittest
from pathlib import Path

from cliffnet.benchmark_splits import partition_records_and_pairs, write_fold, write_protocol_manifest


def fixture():
    records = [
        {"reaction_id": "a1", "target": "A", "conditions": {}},
        {"reaction_id": "a2", "target": "A", "conditions": {}},
        {"reaction_id": "b1", "target": "B", "conditions": {}},
        {"reaction_id": "b2", "target": "B", "conditions": {}},
        {"reaction_id": "c1", "target": "C", "conditions": {}},
        {"reaction_id": "c2", "target": "C", "conditions": {}},
    ]
    assignment = {"A": "train", "B": "validation", "C": "test"}
    pairs = [{"tree_A": f"{x}1", "tree_B": f"{x}2", "preference_label": 1,
              "target_context": {"target": target}, "split": split}
             for x, target, split in (("a", "A", "train"), ("b", "B", "validation"), ("c", "C", "test"))]
    return records, pairs, assignment


class TestBenchmarkSplits(unittest.TestCase):
    def test_partition_names_and_no_observation_overlap(self):
        records, pairs, assignment = fixture()
        result = partition_records_and_pairs(records, pairs, assignment)
        self.assertEqual(set(result), {"train", "benchmark", "test"})
        self.assertEqual([len(result[x]["records"]) for x in result], [2, 2, 2])
        self.assertEqual(result["benchmark"]["pairs"][0]["split"], "validation")
        self.assertEqual(result["benchmark"]["pairs"][0]["partition"], "benchmark")
        memberships = [{r["reaction_id"] for r in result[x]["records"]} for x in result]
        self.assertFalse(any(a & b for i, a in enumerate(memberships) for b in memberships[i + 1:]))

    def test_rejects_cross_split_unknown_and_stale_pairs(self):
        records, pairs, assignment = fixture()
        corruptions = [
            {**pairs[0], "tree_B": "b1"},
            {**pairs[0], "tree_B": "missing"},
            {**pairs[0], "split": "test"},
        ]
        for corrupted in corruptions:
            with self.assertRaises(ValueError):
                partition_records_and_pairs(records, [corrupted], assignment)

    def test_writes_fold_and_marks_unsupported_levels(self):
        records, pairs, assignment = fixture()
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_fold(directory, 0, records, pairs, assignment, {"fixture": True})
            protocol = write_protocol_manifest(directory, [manifest])
            root = Path(directory)
            for split in ("train", "benchmark", "test"):
                self.assertTrue((root / "fold_0" / split / "reactions.jsonl").exists())
                self.assertTrue((root / "fold_0" / split / "pairs.jsonl").exists())
            saved = json.loads((root / "fold_0" / "manifest.json").read_text())
            self.assertEqual(saved["counts"]["benchmark"]["records"], 2)
            self.assertEqual(protocol["benchmark_levels"]["1_single_step_condition_ranking"]["status"], "available")
            self.assertEqual(protocol["benchmark_levels"]["3_true_multistep_route_benchmark"]["status"], "not_materialized")


if __name__ == "__main__":
    unittest.main()
