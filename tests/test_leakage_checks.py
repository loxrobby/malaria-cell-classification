"""Tests for the saved patient-aware splits and leakage checks.

Run from the project root:

    python -m unittest discover -s tests -v

The failure cases modify copies of the split rows in memory. Saved files
and raw images are not changed.
"""

import copy
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import malaria_data as md


def failed_checks(result):
    return {check["check"] for check in result["checks"] if not check["passed"]}


class LeakageCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = md.load_saved_splits()
        cls.manifest = md.read_csv(md.project_path(md.METADATA_DIR / "dataset_manifest.csv"))
        cls.inventory = md.inventory_raw_files()

    def copied_splits(self):
        return copy.deepcopy(self.splits)

    def test_saved_splits_pass(self):
        result = md.run_leakage_checks(self.splits, self.manifest, self.inventory)
        self.assertTrue(result["passed"], failed_checks(result))
        md.assert_leakage_checks(result)

    def test_detects_image_path_in_two_splits(self):
        splits = self.copied_splits()
        splits["validation"].append(copy.deepcopy(splits["train"][0]))
        splits["validation"][-1]["split"] = "validation"
        result = md.run_leakage_checks(splits, self.manifest, self.inventory)
        self.assertIn("same_image_path_in_multiple_splits", failed_checks(result))
        with self.assertRaises(md.AuditError):
            md.assert_leakage_checks(result)

    def test_detects_patient_group_in_two_splits(self):
        splits = self.copied_splits()
        group = splits["train"][0]["patient_group_id"]
        target = next(row for row in splits["test"] if row["patient_group_id"] != group)
        target["patient_group_id"] = group
        result = md.run_leakage_checks(splits, self.manifest, self.inventory)
        self.assertIn("same_patient_group_in_multiple_splits", failed_checks(result))

    def test_detects_duplicate_across_splits(self):
        splits = self.copied_splits()
        source = splits["train"][0]
        target = splits["validation"][0]
        target["sha256"] = source["sha256"]
        target["decoded_pixel_sha256"] = source["decoded_pixel_sha256"]
        result = md.run_leakage_checks(splits, self.manifest, self.inventory)
        self.assertIn("same_exact_duplicate_group_in_multiple_splits", failed_checks(result))

    def test_detects_missing_image(self):
        splits = self.copied_splits()
        splits["test"].pop()
        result = md.run_leakage_checks(splits, self.manifest, self.inventory)
        self.assertIn("image_missing_from_assigned_dataset", failed_checks(result))

    def test_detects_inconsistent_label(self):
        splits = self.copied_splits()
        row = splits["train"][0]
        row["label"] = "0" if str(row["label"]) == "1" else "1"
        result = md.run_leakage_checks(splits, self.manifest, self.inventory)
        self.assertIn("class_label_inconsistent_with_label_mapping", failed_checks(result))

    def test_detects_absent_class(self):
        splits = self.copied_splits()
        splits["validation"] = [row for row in splits["validation"] if int(row["label"]) == 0]
        result = md.run_leakage_checks(splits, self.manifest, self.inventory)
        self.assertIn("class_absent_from_split", failed_checks(result))

    def test_detects_source_image_across_splits(self):
        splits = self.copied_splits()
        splits["test"][0]["source_image_id"] = splits["train"][0]["source_image_id"]
        result = md.run_leakage_checks(splits, self.manifest, self.inventory)
        self.assertIn("same_source_image_in_multiple_splits", failed_checks(result))

    def test_p8_microscope_keys_share_one_group(self):
        groups = {
            md.canonical_patient_group(key)[0]
            for key in md.P8_MICROSCOPE_KEYS
        }
        self.assertEqual(groups, {"P008"})
        assigned = {
            row["split"]
            for rows in self.splits.values()
            for row in rows
            if row["mapping_key"] in md.P8_MICROSCOPE_KEYS
        }
        self.assertEqual(len(assigned), 1)

    def units(self):
        duplicates = md.check_duplicates(self.manifest)
        unit_of_group, _ = md.build_split_units(self.manifest, duplicates)
        return unit_of_group, md._group_statistics(self.manifest, unit_of_group)

    def test_split_assignment_is_reproducible(self):
        unit_of_group, units = self.units()
        assignment, _ = md.assign_split_units_with_quotas(units, seed=md.SPLIT_SEED)
        regenerated = md.create_split_rows(self.manifest, unit_of_group, assignment)
        repeated, _ = md.assign_split_units_with_quotas(units, seed=md.SPLIT_SEED)
        self.assertEqual(assignment, repeated)
        for name in md.SPLIT_NAMES:
            expected = [row["relative_path"] for row in self.splits[name]]
            actual = [row["relative_path"] for row in regenerated[name]]
            self.assertEqual(actual, expected, name)

    def test_largest_remainder_group_quotas(self):
        _, units = self.units()
        quotas = md.stratum_group_quotas(units)
        self.assertEqual(quotas["both_classes"], {"train": 105, "validation": 23, "test": 22})
        self.assertEqual(quotas["uninfected_only"], {"train": 35, "validation": 8, "test": 7})

    def test_saved_splits_meet_stratum_group_quotas(self):
        _, units = self.units()
        assignment = {
            row["patient_group_id"]: name
            for name, rows in self.splits.items()
            for row in rows
        }
        counts = md.quota_counts(units, assignment)
        self.assertEqual(counts, md.stratum_group_quotas(units))
        self.assertEqual(counts["both_classes"], {"train": 105, "validation": 23, "test": 22})
        self.assertEqual(counts["uninfected_only"], {"train": 35, "validation": 8, "test": 7})

    def test_archived_phase2_split_matches_previous_algorithm(self):
        archive = md.project_path(md.SPLIT_ARCHIVE_DIR)
        unit_of_group, units = self.units()
        assignment = md.assign_split_units(units, seed=md.SPLIT_SEED)
        regenerated = md.create_split_rows(self.manifest, unit_of_group, assignment)
        for name in md.SPLIT_NAMES:
            archived = md.read_csv(archive / f"{name}.csv")
            self.assertEqual(archived, regenerated[name], name)

    def test_original_mapping_keys_do_not_cross_splits(self):
        keys = {
            name: {row["mapping_key"] for row in rows}
            for name, rows in self.splits.items()
        }
        self.assertFalse(keys["train"] & keys["validation"])
        self.assertFalse(keys["train"] & keys["test"])
        self.assertFalse(keys["validation"] & keys["test"])

    def test_split_paths_are_relative_and_cover_manifest_once(self):
        paths = [row["relative_path"] for rows in self.splits.values() for row in rows]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(set(paths), {row["relative_path"] for row in self.manifest})
        self.assertTrue(all(path.startswith("data/raw/cell_images/") and "\\" not in path for path in paths))

    def test_split_summary_records_frozen_test_and_hashes(self):
        summary = json.loads(
            md.project_path(md.SPLITS_DIR / "split_summary.json").read_text(encoding="utf-8")
        )
        self.assertTrue(summary["method"]["test_split_frozen_before_training"])
        self.assertEqual(summary["method"]["method_name"], "stratum_group_quotas")
        for name in md.SPLIT_NAMES:
            path = md.project_path(md.SPLITS_DIR / f"{name}.csv")
            recorded = summary["method"]["split_file_sha256"][f"data/splits/{name}.csv"]
            self.assertEqual(recorded, md.sha256_file(path))


if __name__ == "__main__":
    unittest.main()
