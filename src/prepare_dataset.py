"""Run the phase 2 dataset audit and create patient-aware splits.

Usage, from the project root:

    python src/prepare_dataset.py

Existing split files are loaded and checked. They are replaced only when
``--overwrite-splits`` is supplied.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import malaria_data as md


PROVENANCE_PATH = md.MAPPING_DIR / "provenance.json"


def record_provenance(formats: dict) -> dict:
    """Record source information for the saved mapping files.

    The download time is kept from an existing provenance file when the
    saved file hash is unchanged, so rerunning the audit does not rewrite
    the original download date.
    """
    previous = {}
    path = md.project_path(PROVENANCE_PATH)
    if path.is_file():
        previous = {
            item["filename"]: item
            for item in json.loads(path.read_text(encoding="utf-8")).get("files", [])
        }

    known_downloads = {
        "patientid_cellmapping_parasitized.csv": "2026-12-20T18:54:04+02:00",
        "patientid_cellmapping_uninfected.csv": "2026-12-20T18:54:04+02:00",
    }
    files = []
    for class_name, info in md.MAPPING_FILES.items():
        fmt = formats[class_name]
        old = previous.get(info["filename"], {})
        if old.get("sha256") == fmt["sha256"] and old.get("download_datetime"):
            downloaded = old["download_datetime"]
        else:
            downloaded = known_downloads.get(info["filename"]) or datetime.now(timezone.utc).isoformat()
        files.append({
            "filename": info["filename"],
            "saved_path": (md.MAPPING_DIR / info["filename"]).as_posix(),
            "class_name": class_name,
            "source_url": info["source_url"],
            "linked_from": md.DATASHEET_URL,
            "download_datetime": downloaded,
            "http_status": 200,
            "http_last_modified": "Wed, 28 Aug 2024 19:15:07 GMT",
            "size_bytes": fmt["size_bytes"],
            "sha256": fmt["sha256"],
            "format": {
                "line_ending": fmt["line_ending"],
                "utf8_bom": fmt["utf8_bom"],
                "physical_lines": fmt["physical_lines"],
                "parsed_rows": fmt["parsed_rows"],
                "structure": fmt["structure"],
                "one_row_per_image": False,
                "header_row": fmt["has_header_row"],
                "trailing_empty_field_counts": fmt["trailing_empty_field_counts"],
            },
        })
    payload = {
        "description": "Official NLM patient-ID to cell mapping files saved for this project.",
        "files": files,
    }
    md.write_json(path, payload)
    return payload


def markdown_split_summary(summary: dict, coverage: dict, grouping: dict, duplicates: dict, method: dict) -> str:
    lines = [
        "# Split Summary",
        "",
        "Patient-aware training, validation, and test splits for the malaria cell images.",
        "",
        "**The final test split is frozen before model training.** It is reserved for the final evaluation after the model configuration and decision threshold are fixed.",
        "",
        "## Split method",
        "",
        f"- Split rule: `{method.get('method_name', md.SPLIT_METHOD)}`",
        f"- Random seed: `{method['seed']}`",
        f"- Target proportions: train {md.TARGET_FRACTIONS['train']:.0%}, validation {md.TARGET_FRACTIONS['validation']:.0%}, test {md.TARGET_FRACTIONS['test']:.0%}",
        f"- Method: {method['description']}",
        "- The choice of this rule is based on group composition, as proposed in the phase 3 review. Model performance was not used to choose or compare splits.",
        "- The test split is reserved for final evaluation and is not used for tuning or model selection.",
        "- The previous phase 2 split files and their summaries are archived in `data/splits/archive/phase2_patient_aware_split/`.",
        "",
    ]
    if method.get("stratum_group_quotas"):
        lines.extend([
            "### Group-count quotas",
            "",
            "| Stratum | Training quota | Validation quota | Test quota |",
            "| --- | ---: | ---: | ---: |",
        ])
        for stratum, quota in method["stratum_group_quotas"].items():
            lines.append(f"| {stratum} | {quota['train']} | {quota['validation']} | {quota['test']} |")
        lines.extend([
            "",
            "Compromise: validation and test can have different total group counts, because each stratum follows its own quota. Individual images are not moved or sampled to force balance.",
            "",
        ])
    lines.extend([
        "## Images, groups, and classes",
        "",
        "| Split | Images | Target images | Target proportion | Actual proportion | Patient groups | Uninfected images | Uninfected % of split | Parasitized images | Parasitized % of split | Groups with both classes | Uninfected-only groups |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in md.SPLIT_NAMES:
        item = summary["splits"][name]
        lines.append(
            f"| {name} | {item['images']:,} | {item['target_images']:,.1f} | "
            f"{item['target_fraction']:.0%} | {item['actual_fraction']:.2%} | "
            f"{item['patient_groups']} | {item['uninfected_images']:,} | "
            f"{item['uninfected_percentage_of_split']:.2f}% | {item['parasitized_images']:,} | "
            f"{item['parasitized_percentage_of_split']:.2f}% | {item['groups_with_both_classes']} | "
            f"{item['uninfected_only_groups']} |"
        )
    total = summary["total_images"]
    lines.extend([
        f"| total | {total:,} | | | | {grouping['canonical_patient_groups']} | "
        f"{sum(summary['splits'][name]['uninfected_images'] for name in md.SPLIT_NAMES):,} | | "
        f"{sum(summary['splits'][name]['parasitized_images'] for name in md.SPLIT_NAMES):,} | | | |",
        "",
        "Patient groups differ in size, so the actual image proportions can differ from 70/15/15.",
        "",
        "## Mapping coverage",
        "",
        "| Class | Mapping rows | Local PNG files | Local PNG files mapped exactly once | Local files without mapping | Mapped files missing from disk | Repeated mapping entries |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for class_name, item in coverage["classes"].items():
        lines.append(
            f"| {class_name} | {item['mapping_rows']} | {item['local_png_files']:,} | "
            f"{item['local_png_files_mapped_exactly_once']:,} | "
            f"{len(item['local_png_files_without_mapping'])} | "
            f"{len(item['mapped_filenames_missing_from_disk'])} | "
            f"{len(item['filenames_listed_more_than_once'])} |"
        )
    lines.extend([
        "",
        "## Grouping",
        "",
        f"- Distinct original mapping keys across both classes: {grouping['distinct_original_mapping_keys_across_classes']}",
        f"- Canonical patient groups: {grouping['canonical_patient_groups']}",
        f"- Canonical groups containing both classes: {grouping['canonical_groups_by_class_composition'].get('both_classes', 0)}",
        f"- Canonical groups containing only uninfected images: {grouping['canonical_groups_by_class_composition'].get('uninfected_only', 0)}",
        f"- P8 microscope keys `{'` and `'.join(md.P8_MICROSCOPE_KEYS)}` were merged into `{', '.join(grouping['p8_canonical_groups'])}`.",
        "",
        "## Exact duplicates",
        "",
        f"- Byte-identical duplicate groups: {duplicates['byte_identical']['duplicate_groups']}",
        f"- Decoded-pixel-identical duplicate groups: {duplicates['decoded_pixel_identical']['duplicate_groups']}",
        f"- Duplicate groups with conflicting labels: {duplicates['label_conflicts']}",
        f"- Duplicate groups crossing patient groups: {duplicates['duplicate_groups_crossing_patient_groups']}",
        "",
        "## Limitations",
        "",
        "- Canonical groups follow the official mapping keys and the NLM description of the patient token. The 50 uninfected-only mapping keys have no `P<number>` token, so each is treated as its own group under its full mapping key. The mapping files do not independently prove that those 50 keys are 50 different people, or that no unlisted relationship exists between groups.",
        "- The NLM downloads page and the NLM datasheet report different patient counts. They are recorded separately and are not forced to match.",
        "- Near-duplicate images were not searched. That remains a possible later investigation.",
        "- Leakage-check results are saved in `outputs/audit/leakage_checks.json` and `outputs/audit/leakage_checks.md`.",
        "",
    ])
    if method.get("split_file_sha256"):
        lines.extend(["## Split file SHA-256", ""])
        for name, value in method["split_file_sha256"].items():
            lines.append(f"- `{name}`: `{value}`")
        lines.append("")
    return "\n".join(lines)


def markdown_leakage(result: dict) -> str:
    lines = [
        "# Leakage Check Results",
        "",
        f"Overall result: **{'passed' if result['passed'] else 'failed'}**",
        "",
        "| Check | Result | Basis | Calculated details |",
        "| --- | --- | --- | --- |",
    ]
    for check in result["checks"]:
        details = json.dumps(check["details"], ensure_ascii=False)
        details = details.replace("|", "\\|")
        lines.append(
            f"| `{check['check']}` | {'passed' if check['passed'] else 'FAILED'} | {check['basis']} | `{details}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite-splits",
        action="store_true",
        help="Replace existing split CSV files with a newly generated split.",
    )
    args = parser.parse_args()

    audit_dir = md.project_path(md.AUDIT_DIR)
    audit_dir.mkdir(parents=True, exist_ok=True)

    inventory = md.inventory_raw_files()
    mappings, formats = md.load_mappings()
    provenance = record_provenance(formats)
    coverage = md.check_mapping_coverage(inventory, mappings)
    md.write_json(audit_dir / "mapping_coverage.json", coverage)
    if not coverage["passed"]:
        raise md.AuditError(
            "Mapping coverage failed; split creation stopped. "
            + "; ".join(coverage["failures"])
        )

    grouping = md.inspect_grouping(mappings)
    if grouping["cross_class_incompatible_canonical_ids"] or grouping["unexpected_multi_key_groups"]:
        raise md.AuditError("Patient grouping has unresolved identifier conflicts; split creation stopped.")
    if set(grouping["p8_microscope_keys_found"]) != set(md.P8_MICROSCOPE_KEYS) or grouping["p8_canonical_groups"] != ["P008"]:
        raise md.AuditError("The documented P8 microscope entries were not merged as expected; split creation stopped.")

    md.write_csv(
        md.project_path(md.METADATA_DIR / "patient_group_assignments.csv"),
        grouping["assignments"],
        ["mapping_key", "patient_group_id", "rule", "classes", "parasitized_images", "uninfected_images"],
    )
    md.write_csv(
        md.project_path(md.METADATA_DIR / "patient_groups.csv"),
        grouping["groups"],
        [
            "patient_group_id",
            "mapping_keys",
            "mapping_key_count",
            "grouping_rule",
            "class_composition",
            "parasitized_images",
            "uninfected_images",
            "total_images",
        ],
    )
    grouping_report = {key: value for key, value in grouping.items() if key not in {"assignments", "groups"}}
    md.write_json(audit_dir / "patient_grouping.json", grouping_report)

    manifest, unreadable = md.build_manifest(inventory, mappings)
    if unreadable:
        md.write_json(audit_dir / "unreadable_images.json", unreadable)
        raise md.AuditError(f"{len(unreadable)} image files could not be decoded; split creation stopped.")

    expected = sum(item["png_count"] for item in inventory["classes"].values())
    if len(manifest) != expected:
        raise md.AuditError(f"Manifest has {len(manifest)} rows, but {expected} PNG files were found.")

    md.write_csv(md.project_path(md.METADATA_DIR / "dataset_manifest.csv"), manifest, md.MANIFEST_FIELDS)
    md.write_json(audit_dir / "inventory.json", {
        "png_counts": {name: item["png_count"] for name, item in inventory["classes"].items()},
        "total_png": expected,
        "unexpected_files": inventory["unexpected_files"],
        "unexpected_directories": inventory["unexpected_directories"],
        "unreadable_images": unreadable,
        "color_modes": dict(__import__("collections").Counter(row["color_mode"] for row in manifest)),
    })

    duplicates = md.check_duplicates(manifest)
    md.write_json(audit_dir / "duplicate_checks.json", duplicates)

    unit_of_group, duplicate_conflicts = md.build_split_units(manifest, duplicates)
    units = md._group_statistics(manifest, unit_of_group)

    split_paths = [md.project_path(md.SPLITS_DIR / f"{name}.csv") for name in md.SPLIT_NAMES]
    existing = [path for path in split_paths if path.exists()]
    if existing and len(existing) != len(split_paths) and not args.overwrite_splits:
        raise md.AuditError(
            "Only some split files exist: "
            + ", ".join(md.relative_posix(path) for path in existing)
            + ". Inspect them before deciding whether to replace them."
        )

    quotas = md.stratum_group_quotas(units)
    method = {
        "method_name": md.SPLIT_METHOD,
        "seed": md.SPLIT_SEED,
        "description": md.QUOTA_METHOD_DESCRIPTION,
        "stratum_group_quotas": quotas,
        "adopted_in": "Phase 4, before model training",
        "selection_basis": "Group composition rule proposed by the phase 3 split review; model performance was not used.",
        "test_split_frozen_before_training": True,
        "previous_split_archive": md.SPLIT_ARCHIVE_DIR.as_posix(),
        "split_units": len(units),
        "duplicate_relationships_joining_patient_groups": duplicate_conflicts,
        "remaining_uncertainty": (
            "The 50 uninfected-only mapping keys have no patient token. Each is treated "
            "as its own group. The mapping files do not independently establish that "
            "these keys represent 50 different people."
        ),
    }

    if existing and not args.overwrite_splits:
        print("Existing split files found; loading them without overwriting:")
        for path in existing:
            print(" -", md.relative_posix(path))
        splits = md.load_saved_splits()
        split_action = "loaded_existing"
    else:
        assignment, _ = md.assign_split_units_with_quotas(units, seed=md.SPLIT_SEED)
        splits = md.create_split_rows(manifest, unit_of_group, assignment)
        for name in md.SPLIT_NAMES:
            md.write_csv(md.project_path(md.SPLITS_DIR / f"{name}.csv"), splits[name], md.SPLIT_FIELDS)
        split_action = "created" if not existing else "overwritten"

    leakage = md.run_leakage_checks(splits, manifest, inventory)
    md.write_json(audit_dir / "leakage_checks.json", leakage)
    (audit_dir / "leakage_checks.md").write_text(markdown_leakage(leakage), encoding="utf-8")

    method["split_file_sha256"] = {
        f"{md.SPLITS_DIR.as_posix()}/{name}.csv": md.sha256_file(md.project_path(md.SPLITS_DIR / f"{name}.csv"))
        for name in md.SPLIT_NAMES
    }
    saved_assignment = {
        row["patient_group_id"]: name
        for name, rows in splits.items()
        for row in rows
    }
    method["actual_stratum_group_counts"] = md.quota_counts(units, saved_assignment)
    method["actual_counts_match_quotas"] = method["actual_stratum_group_counts"] == quotas

    summary = md.summarize_splits(splits, manifest)
    summary_payload = {
        "split_action": split_action,
        "method": method,
        "summary": summary,
    }
    md.write_json(md.project_path(md.SPLITS_DIR / "split_summary.json"), summary_payload)
    (md.project_path(md.SPLITS_DIR / "split_summary.md")).write_text(
        markdown_split_summary(summary, coverage, grouping, duplicates, method),
        encoding="utf-8",
    )

    print(f"Manifest images: {len(manifest)}")
    print(f"Unexpected non-image files: {len(inventory['unexpected_files'])}")
    print(f"Canonical patient groups: {grouping['canonical_patient_groups']}")
    print(f"Split action: {split_action}")
    for name in md.SPLIT_NAMES:
        item = summary["splits"][name]
        print(
            f"{name}: images={item['images']} groups={item['patient_groups']} "
            f"uninfected={item['uninfected_images']} parasitized={item['parasitized_images']} "
            f"fraction={item['actual_fraction']}"
        )
    for check in leakage["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['check']}")
    print("Mapping files:")
    for item in provenance["files"]:
        print(f" - {item['saved_path']} sha256={item['sha256']}")

    md.assert_leakage_checks(leakage)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except md.AuditError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
