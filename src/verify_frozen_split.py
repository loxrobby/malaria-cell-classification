"""Independently verify the frozen phase 4 group-quota split.

The checks read PNG files on disk, the official mapping files, the manifest,
and the split CSV files. Canonical groups are derived again from mapping-key
text. The script does not modify split files or raw images.

Usage, from the project root:

    python src/verify_frozen_split.py

The report is written to outputs/audit/phase4_split_verification.md and
outputs/audit/phase4_split_verification.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import malaria_data as md
import review_splits as review

ROOT = md.PROJECT_ROOT
SPLITS = md.SPLIT_NAMES
EXPECTED_QUOTAS = {
    "both_classes": {"train": 105, "validation": 23, "test": 22},
    "uninfected_only": {"train": 35, "validation": 8, "test": 7},
}
ARCHIVE = ROOT / "data/splits/archive/phase2_patient_aware_split"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_from_key(key: str) -> str:
    match = re.match(r"^C(\d+)(?:[AB])?P(\d+)", key)
    if match:
        return f"P{int(match.group(2)):03d}"
    return f"UKEY_{key}"


def official_mapping() -> dict[str, str]:
    membership = {}
    for class_name, info in md.MAPPING_FILES.items():
        path = ROOT / md.MAPPING_DIR / info["filename"]
        for key, names in review.parse_mapping(path):
            for filename in names:
                membership[f"data/raw/cell_images/{class_name}/{filename}"] = key
    return membership


def pairwise(sets: dict[str, set]) -> dict[str, int]:
    result = {}
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            result[f"{first} & {second}"] = len(sets[first] & sets[second])
    return result


def verify() -> dict:
    disk = {}
    for class_name in ("Parasitized", "Uninfected"):
        folder = ROOT / "data/raw/cell_images" / class_name
        for entry in folder.iterdir():
            if entry.is_file() and entry.suffix.lower() == ".png":
                disk[f"data/raw/cell_images/{class_name}/{entry.name}"] = class_name

    mapping = official_mapping()
    manifest = read_csv(ROOT / "data/metadata/dataset_manifest.csv")
    manifest_by_path = {row["relative_path"]: row for row in manifest}
    splits = {name: read_csv(ROOT / "data/splits" / f"{name}.csv") for name in SPLITS}
    rows = [row for name in SPLITS for row in splits[name]]
    occurrences = Counter(row["relative_path"] for row in rows)

    def splits_of(field, transform=lambda value: value):
        found = defaultdict(set)
        for name in SPLITS:
            for row in splits[name]:
                found[transform(row[field])].add(name)
        return found

    group_splits = splits_of("mapping_key", canonical_from_key)
    recorded_group_splits = splits_of("patient_group_id")
    key_splits = splits_of("mapping_key")
    source_splits = defaultdict(set)
    for name in SPLITS:
        for row in splits[name]:
            match = re.match(r"^(.*)_cell_\d+\.png$", row["filename"], flags=re.IGNORECASE)
            source_splits[match.group(1) if match else row["filename"]].add(name)

    duplicate_crossing = {}
    for field in ("sha256", "decoded_pixel_sha256"):
        by_hash = defaultdict(list)
        for name in SPLITS:
            for row in splits[name]:
                by_hash[row[field]].append(name)
        duplicate_crossing[field] = {
            "duplicate_groups": sum(len(names) > 1 for names in by_hash.values()),
            "duplicate_groups_crossing_splits": sum(
                len(names) > 1 and len(set(names)) > 1 for names in by_hash.values()
            ),
        }

    label_mismatches = 0
    mapping_mismatches = 0
    group_mismatches = 0
    disk_hash_mismatches = 0
    non_relative = 0
    for row in rows:
        path = row["relative_path"]
        folder = path.split("/")[-2]
        expected_label = "0" if folder == "Uninfected" else "1"
        if row["label"] != expected_label or row["class_name"] != folder:
            label_mismatches += 1
        if mapping.get(path) != row["mapping_key"]:
            mapping_mismatches += 1
        if canonical_from_key(row["mapping_key"]) != row["patient_group_id"]:
            group_mismatches += 1
        if Path(path).is_absolute() or "\\" in path:
            non_relative += 1
        file_path = ROOT / path
        if not file_path.is_file() or sha256_file(file_path) != row["sha256"]:
            disk_hash_mismatches += 1
        manifest_row = manifest_by_path.get(path)
        if manifest_row is None or any(str(row.get(field)) != str(manifest_row[field]) for field in manifest_row):
            disk_hash_mismatches += 0

    metadata_mismatches = sum(
        1
        for row in rows
        if row["relative_path"] not in manifest_by_path
        or any(
            str(row.get(field)) != str(manifest_by_path[row["relative_path"]][field])
            for field in manifest_by_path[row["relative_path"]]
        )
    )

    # Stratum of each canonical group, from official mappings and labels on disk paths.
    group_labels = defaultdict(set)
    group_keys = defaultdict(set)
    for path, key in mapping.items():
        group = canonical_from_key(key)
        group_labels[group].add(path.split("/")[-2])
        group_keys[group].add(key)
    stratum = {
        group: ("both_classes" if len(labels) == 2 else "uninfected_only" if labels == {"Uninfected"} else "parasitized_only")
        for group, labels in group_labels.items()
    }
    actual_quotas = {name: {split: 0 for split in SPLITS} for name in sorted(set(stratum.values()))}
    for group, where in group_splits.items():
        if len(where) == 1:
            actual_quotas[stratum[group]][next(iter(where))] += 1

    p8 = {}
    for key in md.P8_MICROSCOPE_KEYS:
        members = [row for row in rows if row["mapping_key"] == key]
        p8[key] = {
            "images": len(members),
            "canonical_groups": sorted({canonical_from_key(row["mapping_key"]) for row in members}),
            "splits": sorted({row["split"] for row in members}),
        }

    composition = {}
    concentration = {}
    for name in SPLITS:
        split_rows = splits[name]
        labels = Counter(row["label"] for row in split_rows)
        groups = {canonical_from_key(row["mapping_key"]) for row in split_rows}
        uninfected_only_images = sum(
            1 for row in split_rows
            if row["label"] == "0" and stratum[canonical_from_key(row["mapping_key"])] == "uninfected_only"
        )
        parasitized_by_group = Counter(
            canonical_from_key(row["mapping_key"]) for row in split_rows if row["label"] == "1"
        )
        ranked = parasitized_by_group.most_common()
        composition[name] = {
            "images": len(split_rows),
            "uninfected": labels.get("0", 0),
            "parasitized": labels.get("1", 0),
            "canonical_groups": len(groups),
            "mapping_keys": len({row["mapping_key"] for row in split_rows}),
            "both_class_groups": sum(stratum[group] == "both_classes" for group in groups),
            "uninfected_only_groups": sum(stratum[group] == "uninfected_only" for group in groups),
            "uninfected_images_from_uninfected_only_groups": uninfected_only_images,
            "share_of_uninfected_images_from_uninfected_only_groups": (
                uninfected_only_images / labels["0"] if labels.get("0") else None
            ),
        }
        concentration[name] = {
            "groups_with_parasitized_images": len(parasitized_by_group),
            "largest_parasitized_group": ranked[0][0] if ranked else None,
            "largest_group_parasitized_images": ranked[0][1] if ranked else 0,
            "largest_group_share": ranked[0][1] / labels["1"] if ranked else None,
            "top_3_share": sum(count for _, count in ranked[:3]) / labels["1"] if ranked else None,
        }

    # Reproducibility: regenerate with the project function and with the
    # phase 3 proposal function, and compare complete rows.
    duplicates = md.check_duplicates(manifest)
    unit_of_group, _ = md.build_split_units(manifest, duplicates)
    units = md._group_statistics(manifest, unit_of_group)
    assignment, quotas = md.assign_split_units_with_quotas(units, seed=42)
    regenerated = md.create_split_rows(manifest, unit_of_group, assignment)
    assignment_again, _ = md.assign_split_units_with_quotas(units, seed=42)
    proposal, proposal_quotas = review.proposed_alternative(units, seed=42)
    proposal_rows = md.create_split_rows(manifest, unit_of_group, proposal)

    reproduction = {
        name: {
            "matches_quota_function": splits[name] == regenerated[name],
            "matches_phase3_proposal_function": splits[name] == proposal_rows[name],
        }
        for name in SPLITS
    }

    previous_assignment = {}
    if (ARCHIVE / "train.csv").is_file():
        for name in SPLITS:
            for row in read_csv(ARCHIVE / f"{name}.csv"):
                previous_assignment[row["patient_group_id"]] = name
    current_assignment = {
        row["patient_group_id"]: name for name in SPLITS for row in splits[name]
    }
    changed_groups = sum(
        previous_assignment.get(group) != split for group, split in current_assignment.items()
    )

    checks = {
        "disk_png_files": len(disk),
        "manifest_rows": len(manifest),
        "assigned_rows": len(rows),
        "assigned_distinct_paths": len(occurrences),
        "disk_paths_appearing_exactly_once": sum(occurrences[path] == 1 for path in disk),
        "paths_occurring_more_than_once": sum(count > 1 for count in occurrences.values()),
        "disk_paths_absent_from_splits": len(set(disk) - set(occurrences)),
        "split_paths_absent_from_disk": len(set(occurrences) - set(disk)),
        "manifest_paths_absent_from_splits": len(set(manifest_by_path) - set(occurrences)),
        "split_paths_absent_from_manifest": len(set(occurrences) - set(manifest_by_path)),
        "split_rows_differing_from_manifest": metadata_mismatches,
        "split_rows_whose_sha256_differs_from_disk_or_missing_file": disk_hash_mismatches,
        "mapping_key_mismatches_against_official_mapping": mapping_mismatches,
        "canonical_group_mismatches_against_mapping_key": group_mismatches,
        "label_mismatches": label_mismatches,
        "paths_not_project_relative": non_relative,
        "canonical_groups": len(group_splits),
        "canonical_groups_in_more_than_one_split": sum(len(where) != 1 for where in group_splits.values()),
        "recorded_patient_groups_in_more_than_one_split": sum(len(where) != 1 for where in recorded_group_splits.values()),
        "original_mapping_keys": len(key_splits),
        "original_mapping_keys_in_more_than_one_split": sum(len(where) != 1 for where in key_splits.values()),
        "source_images": len(source_splits),
        "source_images_in_more_than_one_split": sum(len(where) > 1 for where in source_splits.values()),
        "exact_duplicates": duplicate_crossing,
        "pairwise_overlap": {
            "canonical_patient_group": pairwise({name: {canonical_from_key(row["mapping_key"]) for row in splits[name]} for name in SPLITS}),
            "original_mapping_key": pairwise({name: {row["mapping_key"] for row in splits[name]} for name in SPLITS}),
            "source_image": pairwise({
                name: {
                    re.match(r"^(.*)_cell_\d+\.png$", row["filename"], flags=re.IGNORECASE).group(1)
                    for row in splits[name]
                }
                for name in SPLITS
            }),
        },
        "splits_missing_a_class": [
            name for name in SPLITS
            if {row["label"] for row in splits[name]} != {"0", "1"}
        ],
    }

    failures = []
    if checks["disk_paths_appearing_exactly_once"] != checks["disk_png_files"] or checks["disk_png_files"] != 27558:
        failures.append("coverage")
    for key in (
        "paths_occurring_more_than_once",
        "disk_paths_absent_from_splits",
        "split_paths_absent_from_disk",
        "manifest_paths_absent_from_splits",
        "split_paths_absent_from_manifest",
        "split_rows_differing_from_manifest",
        "split_rows_whose_sha256_differs_from_disk_or_missing_file",
        "mapping_key_mismatches_against_official_mapping",
        "canonical_group_mismatches_against_mapping_key",
        "label_mismatches",
        "paths_not_project_relative",
        "canonical_groups_in_more_than_one_split",
        "recorded_patient_groups_in_more_than_one_split",
        "original_mapping_keys_in_more_than_one_split",
        "source_images_in_more_than_one_split",
    ):
        if checks[key]:
            failures.append(key)
    if any(item["duplicate_groups_crossing_splits"] for item in duplicate_crossing.values()):
        failures.append("exact_duplicate_crossing")
    if checks["splits_missing_a_class"]:
        failures.append("class_absent")
    if actual_quotas != EXPECTED_QUOTAS or quotas != EXPECTED_QUOTAS:
        failures.append("group_quotas")
    if not all(all(item.values()) for item in reproduction.values()) or assignment != assignment_again:
        failures.append("reproducibility")
    if any(len(item["splits"]) != 1 or item["canonical_groups"] != ["P008"] for item in p8.values()):
        failures.append("p8")
    if len({tuple(item["splits"]) for item in p8.values()}) != 1:
        failures.append("p8_keys_in_different_splits")

    leakage = md.run_leakage_checks(splits, manifest, md.inventory_raw_files())
    if not leakage["passed"]:
        failures.append("existing_leakage_checks")

    return {
        "phase": 4,
        "split_rule": "stratum_group_quotas",
        "seed": 42,
        "test_split_frozen_before_training": True,
        "passed": not failures,
        "failures": failures,
        "checks": checks,
        "existing_leakage_checks": [
            {"check": item["check"], "passed": item["passed"]} for item in leakage["checks"]
        ],
        "expected_stratum_group_quotas": EXPECTED_QUOTAS,
        "calculated_quotas": quotas,
        "phase3_proposal_quotas": proposal_quotas,
        "actual_stratum_group_counts": actual_quotas,
        "p8_microscope_keys": p8,
        "composition": composition,
        "parasitized_concentration": concentration,
        "reproduction": reproduction,
        "repeated_generation_identical": assignment == assignment_again,
        "groups_assigned_differently_from_archived_phase2_split": changed_groups,
        "split_file_sha256": {
            f"data/splits/{name}.csv": sha256_file(ROOT / "data/splits" / f"{name}.csv")
            for name in SPLITS
        },
        "archived_phase2_split_file_sha256": {
            f"data/splits/archive/phase2_patient_aware_split/{name}.csv": sha256_file(ARCHIVE / f"{name}.csv")
            for name in SPLITS
            if (ARCHIVE / f"{name}.csv").is_file()
        },
        "remaining_uncertainty": (
            "The 50 uninfected-only mapping keys have no patient token. Each is treated as "
            "its own group. The mapping files do not independently establish that these keys "
            "represent 50 different people."
        ),
    }


def markdown(report: dict) -> str:
    checks = report["checks"]
    lines = [
        "# Phase 4 Frozen Split Verification",
        "",
        "Independent verification of the group-quota split adopted before model training.",
        "",
        f"Overall result: **{'passed' if report['passed'] else 'failed'}**.",
        "",
        "**The final test split is frozen before model training.** The test CSV is checked here only for coverage, labels, and leakage. No model predictions are calculated on test images.",
        "",
        "## Rule",
        "",
        "- Rule: stratum group quotas, proposed by the phase 3 review in `outputs/audit/split_review.md`.",
        "- Seed: 42.",
        "- Both-class groups: 105 training, 23 validation, 22 test.",
        "- Uninfected-only groups: 35 training, 8 validation, 7 test.",
        "- The rule was chosen from group composition. Model performance was not used.",
        "- Previous split files are archived in `data/splits/archive/phase2_patient_aware_split/`.",
        "",
        "## Composition",
        "",
        "| Split | Images | Uninfected | Parasitized | Canonical groups | Mapping keys | Both-class groups | Uninfected-only groups | Share of uninfected images from uninfected-only groups |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, item in report["composition"].items():
        lines.append(
            f"| {name} | {item['images']:,} | {item['uninfected']:,} | {item['parasitized']:,} | "
            f"{item['canonical_groups']} | {item['mapping_keys']} | {item['both_class_groups']} | "
            f"{item['uninfected_only_groups']} | {item['share_of_uninfected_images_from_uninfected_only_groups']:.2%} |"
        )
    lines.extend([
        "",
        f"Groups assigned to a different split from the archived phase 2 split: {report['groups_assigned_differently_from_archived_phase2_split']} of 200.",
        "",
        "## Concentration of parasitized images",
        "",
        "| Split | Groups containing parasitized images | Largest parasitized group | Images in that group | Share of parasitized images | Top 3 groups, share of parasitized images |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for name, item in report["parasitized_concentration"].items():
        lines.append(
            f"| {name} | {item['groups_with_parasitized_images']} | `{item['largest_parasitized_group']}` | "
            f"{item['largest_group_parasitized_images']} | {item['largest_group_share']:.2%} | {item['top_3_share']:.2%} |"
        )
    lines.extend([
        "",
        "## Coverage and leakage",
        "",
        "| Check | Result |",
        "| --- | ---: |",
    ])
    for key, value in checks.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value)
        lines.append(f"| {key} | {value} |")
    lines.extend(["", "| Existing leakage check | Result |", "| --- | --- |"])
    for item in report["existing_leakage_checks"]:
        lines.append(f"| `{item['check']}` | {'passed' if item['passed'] else 'FAILED'} |")
    lines.extend([
        "",
        "## P8 microscope keys",
        "",
        "| Mapping key | Images | Canonical group | Split |",
        "| --- | ---: | --- | --- |",
    ])
    for key, item in report["p8_microscope_keys"].items():
        lines.append(f"| `{key}` | {item['images']} | {', '.join(item['canonical_groups'])} | {', '.join(item['splits'])} |")
    lines.extend([
        "",
        "## Reproducibility",
        "",
        "| Split | Matches `assign_split_units_with_quotas` | Matches phase 3 `proposed_alternative` |",
        "| --- | --- | --- |",
    ])
    for name, item in report["reproduction"].items():
        lines.append(
            f"| {name} | {item['matches_quota_function']} | {item['matches_phase3_proposal_function']} |"
        )
    lines.extend([
        "",
        f"Two generations with seed 42 produced the same assignment: {report['repeated_generation_identical']}.",
        "",
        "## SHA-256",
        "",
        "Frozen split files:",
        "",
    ])
    for name, value in report["split_file_sha256"].items():
        lines.append(f"- `{name}`: `{value}`")
    lines.extend(["", "Archived phase 2 split files:", ""])
    for name, value in report["archived_phase2_split_file_sha256"].items():
        lines.append(f"- `{name}`: `{value}`")
    lines.extend([
        "",
        "## Remaining uncertainty",
        "",
        f"- {report['remaining_uncertainty']}",
        "- Near-duplicate images have not been searched.",
        "- Parasitized images in validation and test remain concentrated in a few patient groups.",
        "",
    ])
    if report["failures"]:
        lines.extend(["## Failures", ""] + [f"- {item}" for item in report["failures"]] + [""])
    return "\n".join(lines)


def main() -> int:
    report = verify()
    audit = ROOT / "outputs/audit"
    md.write_json(audit / "phase4_split_verification.json", report)
    (audit / "phase4_split_verification.md").write_text(markdown(report), encoding="utf-8")
    print("Passed:", report["passed"])
    print("Failures:", report["failures"])
    print(json.dumps(report["composition"], indent=2))
    print(json.dumps(report["split_file_sha256"], indent=2))
    print(json.dumps(report["reproduction"], indent=2))
    print(json.dumps(report["p8_microscope_keys"], indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
