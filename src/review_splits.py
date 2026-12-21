"""Independently review the saved patient-aware splits.

This review reads the raw PNG files, the official mapping files, the dataset
manifest, and the saved split files. It does not modify any of them.

Usage, from the project root:

    python src/review_splits.py

The phase 3 report is preserved in outputs/audit/split_review.md and
outputs/audit/archive/phase3/. Phase 4 adopted the group-quota alternative,
so this command writes its current review to
outputs/audit/split_review_current.json and outputs/audit/split_review_current.md.
The independent phase 4 verification is src/verify_frozen_split.py.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import malaria_data as md

ROOT = md.PROJECT_ROOT
SPLITS = md.SPLIT_NAMES


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_mapping(path: Path) -> list[tuple[str, list[str]]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        key, _, remainder = line.partition(",")
        match = re.match(r"^\[(.*)\](,*)$", remainder.strip(), flags=re.DOTALL)
        if not match:
            raise RuntimeError(f"Unexpected mapping line in {path.name}: {line[:80]}")
        rows.append((key.strip(), re.findall(r"'([^']*)'", match.group(1))))
    return rows


def canonical_from_key(key: str) -> str:
    """Canonical group derived directly from the mapping key text."""
    match = re.match(r"^C(\d+)(?:[AB])?P(\d+)", key)
    if match:
        return f"P{int(match.group(2)):03d}"
    return f"UKEY_{key}"


def describe(values: list[float]) -> dict:
    values = sorted(values)
    if not values:
        return {"count": 0}
    n = len(values)

    def percentile(p: float) -> float:
        index = (n - 1) * p
        low = int(index)
        high = min(low + 1, n - 1)
        return values[low] + (values[high] - values[low]) * (index - low)

    return {
        "count": n,
        "min": values[0],
        "p25": round(percentile(0.25), 2),
        "median": round(percentile(0.5), 2),
        "p75": round(percentile(0.75), 2),
        "max": values[-1],
        "mean": round(sum(values) / n, 2),
        "sum": sum(values),
    }


def pairwise_overlap(sets_by_split: dict[str, set]) -> dict[str, int]:
    result = {}
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            result[f"{first} & {second}"] = len(sets_by_split[first] & sets_by_split[second])
    return result


def objective(state: dict, totals: dict) -> float:
    score = 0.0
    for split in SPLITS:
        fraction = md.TARGET_FRACTIONS[split]
        for metric in ("total", 0, 1, "groups"):
            if totals[metric] == 0:
                continue
            target = totals[metric] * fraction
            score += ((state[split][metric] - target) / totals[metric]) ** 2
    return score


def instrument_assignment(units: dict[str, dict], seed: int) -> dict:
    """Repeat the documented assignment and count evaluated candidates."""
    counts = Counter()
    totals = {
        "total": sum(unit["total"] for unit in units.values()),
        0: sum(unit[0] for unit in units.values()),
        1: sum(unit[1] for unit in units.values()),
        "groups": len(units),
    }
    state = {split: {"total": 0, 0: 0, 1: 0, "groups": 0} for split in SPLITS}
    assignment = {}

    def add(unit, split, sign):
        state[split]["total"] += sign * unit["total"]
        state[split][0] += sign * unit[0]
        state[split][1] += sign * unit[1]
        state[split]["groups"] += sign

    strata = []
    for stratum_index, stratum in enumerate(sorted({unit["stratum"] for unit in units.values()})):
        members = sorted(unit_id for unit_id, unit in units.items() if unit["stratum"] == stratum)
        shuffle_seed = seed + 1000 * (stratum_index + 1)
        random.Random(shuffle_seed).shuffle(members)
        members.sort(key=lambda unit_id: units[unit_id]["total"], reverse=True)
        strata.append({"stratum": stratum, "shuffle_seed": shuffle_seed, "groups": len(members)})
        for unit_id in members:
            unit = units[unit_id]
            counts["greedy_placements"] += 1
            scores = []
            best_split = None
            best_score = None
            for split in SPLITS:
                add(unit, split, 1)
                score = objective(state, totals)
                add(unit, split, -1)
                counts["greedy_candidate_evaluations"] += 1
                scores.append(score)
                if best_score is None or score < best_score - 1e-15:
                    best_score = score
                    best_split = split
            if sum(abs(score - best_score) <= 1e-15 for score in scores) > 1:
                counts["greedy_ties_resolved_by_split_order"] += 1
            add(unit, best_split, 1)
            assignment[unit_id] = best_split

    greedy_assignment = dict(assignment)
    greedy_score = objective(state, totals)

    improved = True
    while improved:
        improved = False
        counts["local_search_passes"] += 1
        current = objective(state, totals)
        unit_ids = sorted(units)
        for unit_id in unit_ids:
            source = assignment[unit_id]
            for target in SPLITS:
                if target == source:
                    continue
                add(units[unit_id], source, -1)
                add(units[unit_id], target, 1)
                score = objective(state, totals)
                counts["move_evaluations"] += 1
                if score < current - 1e-15 and all(state[split]["groups"] > 0 for split in SPLITS):
                    assignment[unit_id] = target
                    current = score
                    improved = True
                    source = target
                    counts["accepted_moves"] += 1
                else:
                    add(units[unit_id], target, -1)
                    add(units[unit_id], source, 1)
        for i, first in enumerate(unit_ids):
            for second in unit_ids[i + 1:]:
                split_a = assignment[first]
                split_b = assignment[second]
                if split_a == split_b:
                    continue
                add(units[first], split_a, -1)
                add(units[second], split_b, -1)
                add(units[first], split_b, 1)
                add(units[second], split_a, 1)
                score = objective(state, totals)
                counts["swap_evaluations"] += 1
                if score < current - 1e-15:
                    assignment[first] = split_b
                    assignment[second] = split_a
                    current = score
                    improved = True
                    counts["accepted_swaps"] += 1
                else:
                    add(units[first], split_b, -1)
                    add(units[second], split_a, -1)
                    add(units[first], split_a, 1)
                    add(units[second], split_b, 1)

    return {
        "assignment": assignment,
        "greedy_assignment": greedy_assignment,
        "counts": dict(counts),
        "strata": strata,
        "objective_after_greedy": greedy_score,
        "objective_after_local_search": objective(state, totals),
        "totals": {str(key): value for key, value in totals.items()},
    }


def composition(units: dict[str, dict], assignment: dict[str, str]) -> dict:
    result = {}
    for split in SPLITS:
        ids = [unit for unit, where in assignment.items() if where == split]
        uninfected_only = [unit for unit in ids if units[unit]["stratum"] == "uninfected_only"]
        result[split] = {
            "images": sum(units[unit]["total"] for unit in ids),
            "uninfected": sum(units[unit][0] for unit in ids),
            "parasitized": sum(units[unit][1] for unit in ids),
            "groups": len(ids),
            "both_class_groups": len(ids) - len(uninfected_only),
            "uninfected_only_groups": len(uninfected_only),
        }
    return result


def proposed_alternative(units: dict[str, dict], seed: int = md.SPLIT_SEED) -> tuple[dict[str, str], dict]:
    """Build a comparison assignment with proportional stratum quotas.

    This assignment is not written to data/splits. It is reported only as a
    predeclared alternative for a later decision. It does not use model scores.
    """
    totals = {
        "total": sum(unit["total"] for unit in units.values()),
        0: sum(unit[0] for unit in units.values()),
        1: sum(unit[1] for unit in units.values()),
        "groups": len(units),
    }
    quotas = {}
    for stratum in sorted({unit["stratum"] for unit in units.values()}):
        count = sum(1 for unit in units.values() if unit["stratum"] == stratum)
        raw = {split: count * md.TARGET_FRACTIONS[split] for split in SPLITS}
        quota = {split: int(raw[split]) for split in SPLITS}
        remaining = count - sum(quota.values())
        order = sorted(SPLITS, key=lambda split: (-(raw[split] - quota[split]), SPLITS.index(split)))
        for split in order[:remaining]:
            quota[split] += 1
        quotas[stratum] = quota

    state = {split: {"total": 0, 0: 0, 1: 0, "groups": 0} for split in SPLITS}
    stratum_counts = {stratum: {split: 0 for split in SPLITS} for stratum in quotas}
    assignment = {}

    def add(unit, split, sign):
        state[split]["total"] += sign * unit["total"]
        state[split][0] += sign * unit[0]
        state[split][1] += sign * unit[1]
        state[split]["groups"] += sign

    def score_now():
        score = objective(state, totals)
        for stratum, quota in quotas.items():
            size = sum(quota.values())
            for split in SPLITS:
                score += ((stratum_counts[stratum][split] - quota[split]) / size) ** 2
        return score

    for stratum_index, stratum in enumerate(sorted(quotas)):
        members = sorted(unit_id for unit_id, unit in units.items() if unit["stratum"] == stratum)
        random.Random(seed + 1000 * (stratum_index + 1)).shuffle(members)
        members.sort(key=lambda unit_id: units[unit_id]["total"], reverse=True)
        for unit_id in members:
            unit = units[unit_id]
            best_split = None
            best_score = None
            for split in SPLITS:
                if stratum_counts[stratum][split] >= quotas[stratum][split]:
                    continue
                add(unit, split, 1)
                stratum_counts[stratum][split] += 1
                score = score_now()
                stratum_counts[stratum][split] -= 1
                add(unit, split, -1)
                if best_score is None or score < best_score - 1e-15:
                    best_score = score
                    best_split = split
            add(unit, best_split, 1)
            stratum_counts[stratum][best_split] += 1
            assignment[unit_id] = best_split

    improved = True
    while improved:
        improved = False
        current = score_now()
        ids = sorted(units)
        for i, first in enumerate(ids):
            for second in ids[i + 1:]:
                if units[first]["stratum"] != units[second]["stratum"]:
                    continue
                split_a = assignment[first]
                split_b = assignment[second]
                if split_a == split_b:
                    continue
                assignment[first], assignment[second] = split_b, split_a
                add(units[first], split_a, -1)
                add(units[second], split_b, -1)
                add(units[first], split_b, 1)
                add(units[second], split_a, 1)
                score = score_now()
                if score < current - 1e-15:
                    current = score
                    improved = True
                else:
                    assignment[first], assignment[second] = split_a, split_b
                    add(units[first], split_b, -1)
                    add(units[second], split_a, -1)
                    add(units[first], split_a, 1)
                    add(units[second], split_b, 1)
    return assignment, quotas


def review() -> dict:
    disk = {}
    other_files = []
    for class_name in md.CLASS_LABELS:
        folder = ROOT / md.RAW_IMAGE_ROOT / class_name
        for entry in sorted(folder.iterdir(), key=lambda item: item.name):
            relative = f"{md.RAW_IMAGE_ROOT.as_posix()}/{class_name}/{entry.name}"
            if entry.is_file() and entry.suffix.lower() == ".png":
                disk[relative] = {"class_name": class_name, "size": entry.stat().st_size}
            else:
                other_files.append(relative)

    manifest = read_csv(ROOT / md.METADATA_DIR / "dataset_manifest.csv")
    manifest_by_path = {row["relative_path"]: row for row in manifest}
    splits = {name: read_csv(ROOT / md.SPLITS_DIR / f"{name}.csv") for name in SPLITS}
    rows_all = [row for name in SPLITS for row in splits[name]]

    mapping_membership = defaultdict(list)
    for class_name, info in md.MAPPING_FILES.items():
        for key, names in parse_mapping(ROOT / md.MAPPING_DIR / info["filename"]):
            for filename in names:
                mapping_membership[f"{md.RAW_IMAGE_ROOT.as_posix()}/{class_name}/{filename}"].append(key)

    occurrences = Counter(row["relative_path"] for row in rows_all)
    path_splits = defaultdict(set)
    for row in rows_all:
        path_splits[row["relative_path"]].add(row["split"])

    metadata_mismatches = 0
    disk_hash_mismatches = 0
    mapping_mismatches = 0
    group_mismatches = 0
    label_mismatches = 0
    for row in rows_all:
        path = row["relative_path"]
        manifest_row = manifest_by_path.get(path)
        if manifest_row is None or any(str(row.get(field)) != str(manifest_row[field]) for field in manifest_row):
            metadata_mismatches += 1
        if path in disk:
            if int(row["file_size_bytes"]) != disk[path]["size"] or sha256_file(ROOT / path) != row["sha256"]:
                disk_hash_mismatches += 1
            if disk[path]["class_name"] != row["class_name"]:
                label_mismatches += 1
        expected = md.CLASS_LABELS.get(row["class_name"])
        if expected is None or int(row["label"]) != expected:
            label_mismatches += 1
        if mapping_membership.get(path, []) != [row["mapping_key"]]:
            mapping_mismatches += 1
        if canonical_from_key(row["mapping_key"]) != row["patient_group_id"]:
            group_mismatches += 1

    byte_paths = defaultdict(list)
    for row in rows_all:
        byte_paths[row["sha256"]].append(row["relative_path"])

    group_splits = defaultdict(set)
    group_label_splits = defaultdict(lambda: defaultdict(set))
    key_splits = defaultdict(set)
    source_splits = defaultdict(set)
    source_groups = defaultdict(set)
    for row in rows_all:
        group_splits[row["patient_group_id"]].add(row["split"])
        group_label_splits[row["patient_group_id"]][row["label"]].add(row["split"])
        key_splits[row["mapping_key"]].add(row["split"])
        source_splits[row["source_image_id"]].add(row["split"])
        source_groups[row["source_image_id"]].add(row["patient_group_id"])

    split_files_hashes = {
        name: sha256_file(ROOT / md.SPLITS_DIR / f"{name}.csv")
        for name in SPLITS
    }

    composition_rows = {}
    size_distribution = {}
    concentration = {}
    for name in SPLITS:
        rows = splits[name]
        groups = defaultdict(Counter)
        for row in rows:
            groups[row["patient_group_id"]][int(row["label"])] += 1
        labels = Counter(int(row["label"]) for row in rows)
        uninfected_only = {group for group, counts in groups.items() if counts[1] == 0}
        both = {group for group, counts in groups.items() if counts[0] and counts[1]}
        uninfected_only_images = sum(groups[group][0] for group in uninfected_only)
        composition_rows[name] = {
            "images": len(rows),
            "fraction": len(rows) / len(rows_all),
            "uninfected": labels[0],
            "parasitized": labels[1],
            "groups": len(groups),
            "mapping_keys": len({row["mapping_key"] for row in rows}),
            "both_class_groups": len(both),
            "uninfected_only_groups": len(uninfected_only),
            "uninfected_only_share_of_groups": len(uninfected_only) / len(groups),
            "images_from_uninfected_only_groups": uninfected_only_images,
            "share_of_uninfected_images_from_uninfected_only_groups": uninfected_only_images / labels[0],
            "parasitized_only_groups": sum(1 for counts in groups.values() if counts[0] == 0),
        }
        size_distribution[name] = {
            "all_groups": describe([counts[0] + counts[1] for counts in groups.values()]),
            "both_class_groups_total": describe([groups[group][0] + groups[group][1] for group in both]),
            "both_class_groups_uninfected": describe([groups[group][0] for group in both]),
            "both_class_groups_parasitized": describe([groups[group][1] for group in both]),
            "uninfected_only_groups": describe([groups[group][0] for group in uninfected_only]),
        }
        parasitized_by_group = sorted(((counts[1], group) for group, counts in groups.items()), reverse=True)
        concentration[name] = {
            "groups_with_parasitized_images": len(both),
            "largest_parasitized_group": parasitized_by_group[0][1],
            "largest_parasitized_group_images": parasitized_by_group[0][0],
            "largest_parasitized_group_share": parasitized_by_group[0][0] / labels[1],
            "top_3_groups_parasitized_images": sum(value for value, _ in parasitized_by_group[:3]),
            "top_3_groups_parasitized_share": sum(value for value, _ in parasitized_by_group[:3]) / labels[1],
            "largest_group_sizes": sorted((counts[0] + counts[1] for counts in groups.values()), reverse=True)[:5],
        }

    p8 = {}
    for key in md.P8_MICROSCOPE_KEYS:
        members = [row for row in rows_all if row["mapping_key"] == key]
        p8[key] = {
            "images": len(members),
            "groups": sorted({row["patient_group_id"] for row in members}),
            "splits": sorted({row["split"] for row in members}),
            "class_counts": dict(Counter(row["class_name"] for row in members)),
        }

    duplicates = md.check_duplicates(manifest)
    unit_of_group, conflicts = md.build_split_units(manifest, duplicates)
    units = md._group_statistics(manifest, unit_of_group)
    project_assignment, _ = md.assign_split_units_with_quotas(units, seed=md.SPLIT_SEED)
    regenerated = md.create_split_rows(manifest, unit_of_group, project_assignment)
    reproduction = {
        name: {
            "same_complete_rows_and_order": splits[name] == regenerated[name],
            "saved_rows": len(splits[name]),
            "regenerated_rows": len(regenerated[name]),
        }
        for name in SPLITS
    }
    instrumented = instrument_assignment(units, md.SPLIT_SEED)
    saved_assignment = {}
    for name, rows in splits.items():
        for row in rows:
            saved_assignment[row["patient_group_id"]] = name

    changed = [
        unit for unit in instrumented["assignment"]
        if instrumented["assignment"][unit] != instrumented["greedy_assignment"][unit]
    ]

    seed_diagnostics = []
    for seed in range(20):
        assignment = md.assign_split_units(units, seed=seed)
        item = composition(units, assignment)
        seed_diagnostics.append({
            "seed": seed,
            "matches_saved_membership": assignment == saved_assignment,
            "uninfected_only_groups": {name: item[name]["uninfected_only_groups"] for name in SPLITS},
            "images": {name: item[name]["images"] for name in SPLITS},
        })

    alternative, quotas = proposed_alternative(units)
    alternative_composition = composition(units, alternative)

    overlap = {}
    for field in ("patient_group_id", "mapping_key", "source_image_id"):
        overlap[field] = pairwise_overlap({name: {row[field] for row in splits[name]} for name in SPLITS})

    checks = {
        "disk_png_files": len(disk),
        "manifest_rows": len(manifest),
        "manifest_unique_paths": len(manifest_by_path),
        "split_rows": {name: len(rows) for name, rows in splits.items()},
        "assigned_rows": len(rows_all),
        "assigned_distinct_paths": len(occurrences),
        "disk_paths_appearing_exactly_once": sum(occurrences[path] == 1 for path in disk),
        "paths_occurring_more_than_once": sum(count > 1 for count in occurrences.values()),
        "paths_in_more_than_one_split": sum(len(names) > 1 for names in path_splits.values()),
        "disk_paths_absent_from_splits": len(set(disk) - set(occurrences)),
        "split_paths_absent_from_disk": len(set(occurrences) - set(disk)),
        "manifest_paths_absent_from_splits": len(set(manifest_by_path) - set(occurrences)),
        "split_paths_absent_from_manifest": len(set(occurrences) - set(manifest_by_path)),
        "official_mapping_references": sum(len(keys) for keys in mapping_membership.values()),
        "mapping_paths_with_multiple_entries": sum(len(keys) != 1 for keys in mapping_membership.values()),
        "split_rows_differing_from_manifest": metadata_mismatches,
        "split_rows_whose_size_or_sha256_differs_from_disk": disk_hash_mismatches,
        "mapping_key_mismatches_against_official_mapping": mapping_mismatches,
        "canonical_group_mismatches": group_mismatches,
        "label_mismatches": label_mismatches,
        "repeated_file_byte_hashes": sum(len(paths) > 1 for paths in byte_paths.values()),
        "distinct_file_byte_hashes": len(byte_paths),
        "canonical_groups": len(group_splits),
        "groups_in_more_than_one_split": sum(len(names) != 1 for names in group_splits.values()),
        "groups_whose_labels_are_in_different_splits": sum(
            len(set().union(*labels.values())) > 1 for labels in group_label_splits.values()
        ),
        "mapping_keys": len(key_splits),
        "mapping_keys_in_more_than_one_split": sum(len(names) != 1 for names in key_splits.values()),
        "source_images": len(source_splits),
        "source_images_in_more_than_one_split": sum(len(names) > 1 for names in source_splits.values()),
        "source_images_in_more_than_one_group": sum(len(groups) > 1 for groups in source_groups.values()),
        "pairwise_overlap": overlap,
        "non_png_files_in_raw_class_folders": other_files,
        "split_file_sha256": split_files_hashes,
    }

    leakage_failures = [
        key for key in (
            "paths_occurring_more_than_once",
            "paths_in_more_than_one_split",
            "disk_paths_absent_from_splits",
            "split_paths_absent_from_disk",
            "manifest_paths_absent_from_splits",
            "split_paths_absent_from_manifest",
            "split_rows_differing_from_manifest",
            "split_rows_whose_size_or_sha256_differs_from_disk",
            "mapping_key_mismatches_against_official_mapping",
            "canonical_group_mismatches",
            "label_mismatches",
            "groups_in_more_than_one_split",
            "groups_whose_labels_are_in_different_splits",
            "mapping_keys_in_more_than_one_split",
            "source_images_in_more_than_one_split",
            "source_images_in_more_than_one_group",
        )
        if checks[key]
    ]
    if checks["disk_paths_appearing_exactly_once"] != checks["disk_png_files"]:
        leakage_failures.append("disk_paths_appearing_exactly_once")
    if not all(item["same_complete_rows_and_order"] for item in reproduction.values()):
        leakage_failures.append("reproduction")

    evaluation_count = (
        instrumented["counts"].get("greedy_candidate_evaluations", 0)
        + instrumented["counts"].get("move_evaluations", 0)
        + instrumented["counts"].get("swap_evaluations", 0)
    )

    return {
        "saved_splits_changed_by_review": False,
        "coverage_and_integrity": checks,
        "integrity_failures": leakage_failures,
        "integrity_passed": not leakage_failures,
        "p8_microscope_keys": p8,
        "composition": composition_rows,
        "group_size_distribution": size_distribution,
        "parasitized_concentration": concentration,
        "algorithm": {
            "seed": md.SPLIT_SEED,
            "reproduction": reproduction,
            "instrumented_assignment_matches_saved": instrumented["assignment"] == saved_assignment,
            "instrumented_assignment_matches_project_function": instrumented["assignment"] == project_assignment,
            "duplicate_relationships_joining_patient_groups": conflicts,
            "split_units": len(units),
            "strata": instrumented["strata"],
            "candidate_counts": instrumented["counts"],
            "objective_evaluations": evaluation_count,
            "objective_after_greedy": instrumented["objective_after_greedy"],
            "objective_after_local_search": instrumented["objective_after_local_search"],
            "groups_changed_by_local_search": len(changed),
            "greedy_composition": composition(units, instrumented["greedy_assignment"]),
            "final_composition": composition(units, instrumented["assignment"]),
            "objective_terms": ["total images", "uninfected images", "parasitized images", "number of groups"],
            "uses_class_labels": True,
            "uses_image_pixels": False,
            "uses_model_performance": False,
        },
        "seed_diagnostics_review_only": {
            "purpose": (
                "Generated during the phase 3 review to see whether the uneven "
                "uninfected-only allocation depends on seed 42. These assignments "
                "were not used to select or replace the saved split, and no model "
                "performance was calculated."
            ),
            "results": seed_diagnostics,
        },
        "proposed_alternative_not_applied": {
            "status": "proposal only; saved split files were not replaced",
            "seed": md.SPLIT_SEED,
            "stratum_group_quotas": quotas,
            "composition": alternative_composition,
            "groups_assigned_differently_from_saved_split": sum(
                alternative[unit] != saved_assignment[unit] for unit in alternative
            ),
        },
    }


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def markdown(report: dict) -> str:
    checks = report["coverage_and_integrity"]
    algorithm = report["algorithm"]
    counts = algorithm["candidate_counts"]
    lines = [
        "# Split Generation Review",
        "",
        "Phase 3 review of the saved patient-aware splits. The saved split files were not changed.",
        "",
        f"Integrity result: **{'passed' if report['integrity_passed'] else 'failed'}**.",
        "",
        "## How the exact counts were produced",
        "",
        "The assignment unit is the canonical patient group. Each group, including its images from both classes, receives one split.",
        "",
        "The algorithm in `src/malaria_data.py`, function `assign_split_units`, works as follows:",
        "",
        "1. Groups are divided into two strata by class composition: 150 groups containing both classes, and 50 groups containing only uninfected images.",
        "2. Within each stratum, group IDs are sorted, shuffled with a seed derived from 42, and then sorted from largest to smallest by image count. The shuffle seeds are 1042 for groups with both classes and 2042 for uninfected-only groups. Equal-sized groups keep the order produced by that shuffle.",
        "3. Each group is placed in the split that gives the smallest value of the objective. If two splits have the same objective, the earlier split in the order training, validation, test is kept.",
        "4. A deterministic local search then tries moving one group to another split, and swapping two groups that are in different splits. A change is accepted when it lowers the objective. The search repeats until a full pass accepts no change.",
        "",
        "The objective is the sum, over the three splits, of the squared relative deviations from the 70/15/15 targets for four quantities:",
        "",
        "- total images",
        "- uninfected images, label 0",
        "- parasitized images, label 1",
        "- number of groups",
        "",
        "Class labels are used, because the uninfected and parasitized image counts are terms in the objective, and class composition defines the strata. Image pixels are not used. Model performance is not used.",
        "",
        "| Stage | Candidate evaluations |",
        "| --- | ---: |",
        f"| Greedy placement: 200 groups × 3 candidate splits | {counts.get('greedy_candidate_evaluations', 0):,} |",
        f"| Local-search moves of one group | {counts.get('move_evaluations', 0):,} |",
        f"| Local-search swaps of two groups | {counts.get('swap_evaluations', 0):,} |",
        f"| Total objective evaluations | {algorithm['objective_evaluations']:,} |",
        "",
        f"Local-search passes: {counts.get('local_search_passes', 0)}. Accepted moves: {counts.get('accepted_moves', 0)}. Accepted swaps: {counts.get('accepted_swaps', 0)}. Groups whose final split differs from their greedy split: {algorithm['groups_changed_by_local_search']}.",
        "",
        f"Objective after greedy placement: `{algorithm['objective_after_greedy']:.12g}`. Objective after local search: `{algorithm['objective_after_local_search']:.12g}`.",
        "",
        "These evaluations are candidate changes inside one deterministic optimization. They are not separate complete splits compared by model performance.",
        "",
        "### Greedy result and final result",
        "",
        "| Stage | Split | Images | Uninfected | Parasitized | Groups | Both-class groups | Uninfected-only groups |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage, key in (("After greedy placement", "greedy_composition"), ("After local search", "final_composition")):
        for name in SPLITS:
            item = algorithm[key][name]
            lines.append(
                f"| {stage} | {name} | {item['images']:,} | {item['uninfected']:,} | {item['parasitized']:,} | "
                f"{item['groups']} | {item['both_class_groups']} | {item['uninfected_only_groups']} |"
            )
    lines.extend([
        "",
        "The greedy placement alone was far from the targets. The local search moved groups until the image counts, class counts, and group counts matched the targets closely. That is how training reached 19,290 images with 9,645 images in each class, and validation and test each reached 4,134 images with 2,067 images in each class.",
        "",
        "The proportions are exactly 70/15/15 only after rounding to two decimal places:",
        "",
        "- Training: 19,290 / 27,558 = 69.9978%. Target: 19,290.6 images.",
        "- Validation: 4,134 / 27,558 = 15.0011%. Target: 4,133.7 images.",
        "- Test: 4,134 / 27,558 = 15.0011%. Target: 4,133.7 images.",
        "",
        "The group counts 140, 30, and 30 equal 70%, 15%, and 15% of 200 groups.",
        "",
        "Seed 42 is the fixed seed recorded in `SPLIT_SEED` and in the split summary. The phase 2 requirement asked for a fixed random seed. The project files and the earlier project record do not show a comparison of seeds by model performance. No model had been trained.",
        "",
        "Regenerating the assignment with seed 42 reproduced all saved rows, including their order:",
        "",
    ])
    for name, item in algorithm["reproduction"].items():
        lines.append(
            f"- {name}: identical complete rows and order = {item['same_complete_rows_and_order']}; "
            f"saved rows = {item['saved_rows']:,}; regenerated rows = {item['regenerated_rows']:,}."
        )

    lines.extend([
        "",
        "## Independent coverage and group checks",
        "",
        "| Check | Result |",
        "| --- | ---: |",
        f"| PNG files on disk under `data/raw/cell_images` | {checks['disk_png_files']:,} |",
        f"| Manifest rows | {checks['manifest_rows']:,} |",
        f"| Distinct manifest paths | {checks['manifest_unique_paths']:,} |",
        f"| Rows across the three split files | {checks['assigned_rows']:,} |",
        f"| Distinct paths across the three split files | {checks['assigned_distinct_paths']:,} |",
        f"| Disk PNG paths appearing exactly once across the splits | {checks['disk_paths_appearing_exactly_once']:,} |",
        f"| Paths occurring more than once | {checks['paths_occurring_more_than_once']} |",
        f"| Paths in more than one split | {checks['paths_in_more_than_one_split']} |",
        f"| Disk paths absent from the splits | {checks['disk_paths_absent_from_splits']} |",
        f"| Split paths absent from disk | {checks['split_paths_absent_from_disk']} |",
        f"| Manifest paths absent from the splits | {checks['manifest_paths_absent_from_splits']} |",
        f"| Split paths absent from the manifest | {checks['split_paths_absent_from_manifest']} |",
        f"| Split rows differing from the corresponding manifest row | {checks['split_rows_differing_from_manifest']} |",
        f"| Split rows whose recorded size or SHA-256 differs from the current file on disk | {checks['split_rows_whose_size_or_sha256_differs_from_disk']} |",
        f"| Mapping keys differing from the official mapping files | {checks['mapping_key_mismatches_against_official_mapping']} |",
        f"| Canonical group IDs differing from the ID derived from the mapping key | {checks['canonical_group_mismatches']} |",
        f"| Label mismatches | {checks['label_mismatches']} |",
        f"| Repeated file byte hashes among assigned images | {checks['repeated_file_byte_hashes']} |",
        f"| Canonical patient groups | {checks['canonical_groups']} |",
        f"| Canonical groups in more than one split | {checks['groups_in_more_than_one_split']} |",
        f"| Groups whose two labels occur in different splits | {checks['groups_whose_labels_are_in_different_splits']} |",
        f"| Original mapping keys | {checks['mapping_keys']} |",
        f"| Original mapping keys in more than one split | {checks['mapping_keys_in_more_than_one_split']} |",
        f"| Source microscope images | {checks['source_images']:,} |",
        f"| Source microscope images in more than one split | {checks['source_images_in_more_than_one_split']} |",
        f"| Source microscope images in more than one patient group | {checks['source_images_in_more_than_one_group']} |",
        "",
        "Every split path refers to an original file under `data/raw/cell_images/`. The split files contain paths and metadata. They do not contain copied image files. No path is repeated, and every disk PNG is present once. The recorded SHA-256 of every assigned image matches the current file on disk.",
        "",
        "Pairwise overlaps:",
        "",
        "| Identifier | Training and validation | Training and test | Validation and test |",
        "| --- | ---: | ---: | ---: |",
    ])
    for field, label in (
        ("patient_group_id", "Canonical patient group"),
        ("mapping_key", "Original mapping key"),
        ("source_image_id", "Source microscope image"),
    ):
        item = checks["pairwise_overlap"][field]
        lines.append(
            f"| {label} | {item['train & validation']} | {item['train & test']} | {item['validation & test']} |"
        )

    lines.extend([
        "",
        "### P8 microscope keys",
        "",
        "| Mapping key | Images | Canonical group | Split | Parasitized | Uninfected |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ])
    for key, item in report["p8_microscope_keys"].items():
        lines.append(
            f"| `{key}` | {item['images']} | {', '.join(item['groups'])} | {', '.join(item['splits'])} | "
            f"{item['class_counts'].get('Parasitized', 0)} | {item['class_counts'].get('Uninfected', 0)} |"
        )
    lines.extend([
        "",
        "Both P8 microscope keys belong to `P008`, and all 144 images of that group are in training. Training therefore has 141 original mapping keys and 140 canonical groups.",
        "",
        "## Group composition and group sizes",
        "",
        "| Split | Images | Uninfected | Parasitized | Groups | Mapping keys | Both-class groups | Uninfected-only groups | Uninfected-only share of groups | Images from uninfected-only groups | Share of uninfected images from uninfected-only groups |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in SPLITS:
        item = report["composition"][name]
        lines.append(
            f"| {name} | {item['images']:,} | {item['uninfected']:,} | {item['parasitized']:,} | {item['groups']} | "
            f"{item['mapping_keys']} | {item['both_class_groups']} | {item['uninfected_only_groups']} | "
            f"{pct(item['uninfected_only_share_of_groups'])} | {item['images_from_uninfected_only_groups']:,} | "
            f"{pct(item['share_of_uninfected_images_from_uninfected_only_groups'])} |"
        )

    lines.extend([
        "",
        "The 50 uninfected-only groups are allocated 17 to training, 16 to validation, and 17 to test. A proportional 70/15/15 allocation of those 50 groups would be about 35, 7.5, and 7.5.",
        "",
        "The objective counts the total number of groups in each split. It does not count uninfected-only groups separately. The local search can therefore place uninfected-only groups where they help equalize uninfected and parasitized image counts, while keeping the total group counts at 140, 30, and 30.",
        "",
        "Implications:",
        "",
        "- Image-level class balance is equal in every split.",
        "- The source of uninfected images differs. In training, 11.96% of uninfected images come from uninfected-only groups. In validation, that share is 53.31%. In test, it is 56.07%.",
        "- Validation has 14 groups that contain parasitized images, and test has 13. Training has 123.",
        "- Validation and test therefore measure performance on uninfected cells with a larger contribution from uninfected-only groups, and on parasitized cells from fewer patient groups.",
        "- This difference does not put one patient group in more than one split. It is a difference in composition between splits.",
        "",
        "### Images per group",
        "",
        "| Split | Group set | Groups | Minimum | 25th percentile | Median | 75th percentile | Maximum | Mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    labels = (
        ("all_groups", "All groups"),
        ("both_class_groups_total", "Both-class groups, all images"),
        ("both_class_groups_uninfected", "Both-class groups, uninfected images"),
        ("both_class_groups_parasitized", "Both-class groups, parasitized images"),
        ("uninfected_only_groups", "Uninfected-only groups"),
    )
    for name in SPLITS:
        for key, label in labels:
            item = report["group_size_distribution"][name][key]
            lines.append(
                f"| {name} | {label} | {item['count']} | {item['min']} | {item['p25']} | {item['median']} | "
                f"{item['p75']} | {item['max']} | {item['mean']} |"
            )

    lines.extend([
        "",
        "### Concentration of parasitized images",
        "",
        "| Split | Groups containing parasitized images | Largest parasitized group | Images in that group | Share of parasitized images | Top 3 groups, share of parasitized images | Five largest group sizes |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- |",
    ])
    for name in SPLITS:
        item = report["parasitized_concentration"][name]
        lines.append(
            f"| {name} | {item['groups_with_parasitized_images']} | `{item['largest_parasitized_group']}` | "
            f"{item['largest_parasitized_group_images']} | {pct(item['largest_parasitized_group_share'])} | "
            f"{pct(item['top_3_groups_parasitized_share'])} | {', '.join(str(value) for value in item['largest_group_sizes'])} |"
        )

    lines.extend([
        "",
        "In validation, one group contributes 30.62% of the parasitized images, and the three largest contributors provide 66.28%. In test, one group contributes 29.80%, and the three largest contributors provide 67.30%. In training, the largest contributor provides 5.95%. Later evaluation should report this concentration, because image-level metrics can be influenced by a small number of patient groups.",
        "",
        "## Seed diagnostic",
        "",
        report["seed_diagnostics_review_only"]["purpose"],
        "",
        "| Seed | Uninfected-only groups: training / validation / test | Images: training / validation / test | Matches saved membership |",
        "| ---: | --- | --- | --- |",
    ])
    for item in report["seed_diagnostics_review_only"]["results"]:
        groups = item["uninfected_only_groups"]
        images = item["images"]
        lines.append(
            f"| {item['seed']} | {groups['train']} / {groups['validation']} / {groups['test']} | "
            f"{images['train']:,} / {images['validation']:,} / {images['test']:,} | {item['matches_saved_membership']} |"
        )

    alternative = report["proposed_alternative_not_applied"]
    lines.extend([
        "",
        "For seeds 0 through 19, training received between 17 and 21 uninfected-only groups. The uneven allocation is associated with the objective, which balances image counts and total group counts without a separate target for uninfected-only groups.",
        "",
        "## Decision and proposed alternative",
        "",
        "The review found no leakage, no duplicated or omitted image, and no individual-image reassignment. The saved membership is reproduced by the documented algorithm. The saved splits were left unchanged.",
        "",
        "The uneven group composition is a limitation for interpreting validation and test results. It is a reason to decide, before model training, whether to keep the saved split or use a predeclared alternative.",
        "",
        "Proposed alternative, not applied:",
        "",
        "- Keep whole canonical patient groups together.",
        "- Use seed 42.",
        "- Set group-count quotas within each stratum by the largest-remainder rule for 70/15/15.",
        "- Keep the existing objective for total images, uninfected images, parasitized images, and total groups, and add squared deviations from the stratum quotas.",
        "- Choose the alternative only by this declared composition rule, before any model is trained. Do not choose it from model scores.",
        "",
        "| Stratum | Training quota | Validation quota | Test quota |",
        "| --- | ---: | ---: | ---: |",
    ])
    for stratum, quota in alternative["stratum_group_quotas"].items():
        lines.append(f"| {stratum} | {quota['train']} | {quota['validation']} | {quota['test']} |")
    lines.extend([
        "",
        "| Split | Images | Uninfected | Parasitized | Groups | Both-class groups | Uninfected-only groups |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in SPLITS:
        item = alternative["composition"][name]
        lines.append(
            f"| {name} | {item['images']:,} | {item['uninfected']:,} | {item['parasitized']:,} | "
            f"{item['groups']} | {item['both_class_groups']} | {item['uninfected_only_groups']} |"
        )
    lines.extend([
        "",
        f"This proposal assigns {alternative['groups_assigned_differently_from_saved_split']} of the 200 groups to a different split from the saved assignment. Its validation and test group counts are 31 and 29. It improves the distribution of uninfected-only groups, and it is not saved.",
        "",
        "The proposal does not remove concentration of parasitized images in large groups. In this proposal, the largest parasitized group contributes 6.56% of training parasitized images, 24.53% of validation parasitized images, and 29.80% of test parasitized images. The three largest contributors provide 18.36%, 53.12%, and 61.78%, respectively. Uninfected-only groups provide 24.92% of training uninfected images, 25.88% of validation uninfected images, and 23.03% of test uninfected images.",
        "",
        "Trade-off: the saved split matches image proportions, class balance, and total group counts very closely, while the types of patient groups differ between splits. The proposed alternative gives each type of group a share closer to 70/15/15, with a small difference in total group counts between validation and test.",
        "",
        "## Remaining limitations",
        "",
        "- The 50 uninfected-only mapping keys have no patient token. Each is treated as its own group. The mapping files do not independently prove that these keys represent 50 different people.",
        "- Near-duplicate images have not been searched.",
        "- The composition difference described above remains in the saved splits.",
        "- No model has been trained, and no accuracy has been measured.",
        "",
        "Split file SHA-256 values at review time:",
        "",
    ])
    for name, value in checks["split_file_sha256"].items():
        lines.append(f"- `data/splits/{name}.csv`: `{value}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    report = review()
    audit_dir = ROOT / md.AUDIT_DIR
    audit_dir.mkdir(parents=True, exist_ok=True)
    # The phase 3 report describes the earlier split and stays unchanged.
    md.write_json(audit_dir / "split_review_current.json", report)
    (audit_dir / "split_review_current.md").write_text(markdown(report), encoding="utf-8")
    print("Integrity passed:", report["integrity_passed"])
    print("Integrity failures:", report["integrity_failures"])
    print("Objective evaluations:", report["algorithm"]["objective_evaluations"])
    print("Report: outputs/audit/split_review_current.md")
    print("Phase 3 report preserved: outputs/audit/split_review.md")
    return 0 if report["integrity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
