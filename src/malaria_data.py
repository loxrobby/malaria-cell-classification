"""Dataset audit, patient grouping, and patient-aware splitting.

All paths used by this module are resolved from the project root, which is
the parent directory of ``src``. Output files store project-relative paths
with forward slashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_IMAGE_ROOT = Path("data/raw/cell_images")
MAPPING_DIR = Path("data/metadata/patient_mappings")
METADATA_DIR = Path("data/metadata")
SPLITS_DIR = Path("data/splits")
AUDIT_DIR = Path("outputs/audit")

CLASS_LABELS = {"Uninfected": 0, "Parasitized": 1}
LABEL_TO_CLASS = {label: name for name, label in CLASS_LABELS.items()}
SPLIT_NAMES = ("train", "validation", "test")
TARGET_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLIT_SEED = 42

MAPPING_FILES = {
    "Parasitized": {
        "filename": "patientid_cellmapping_parasitized.csv",
        "source_url": "https://data.lhncbc.nlm.nih.gov/public/Malaria/patientid_cellmapping_parasitized.csv",
    },
    "Uninfected": {
        "filename": "patientid_cellmapping_uninfected.csv",
        "source_url": "https://data.lhncbc.nlm.nih.gov/public/Malaria/patientid_cellmapping_uninfected.csv",
    },
}
DATASHEET_URL = (
    "https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/"
    "malaria-datasheet.html"
)

# The NLM downloads page says the patient ID is encoded in the cell name and
# gives "P1" as the patient ID in "C33P1thinF_IMG_20150619_114756a_cell_179.png".
# The pattern is anchored at the start and requires the C-number before P.
# It is accepted only after every mapping key has been checked against it.
PATIENT_TOKEN_PATTERN = re.compile(r"^C(?P<c_number>\d+)(?:[AB])?P(?P<p_number>\d+)")
ANY_P_TOKEN_PATTERN = re.compile(r"P\d+")

# NLM downloads page: the slide images for parasitized patient ID
# "C47P8thinOriginal" are read from two different microscope models.
P8_MICROSCOPE_KEYS = (
    "C47P8thinOriginalOlympusCX21",
    "C47P8thin_Original_Motic",
)
P8_MERGE_REASON = (
    "The NLM downloads page states that the slide images for the parasitized "
    "patient ID 'C47P8thinOriginal' are read from two different microscope "
    "models (Olympus and Motif; the filenames use 'Motic'). Both mapping keys "
    "contain patient token P8 and case number C47, and both occur in both classes."
)

MANIFEST_FIELDS = [
    "relative_path",
    "filename",
    "class_name",
    "label",
    "mapping_key",
    "patient_group_id",
    "mapping_status",
    "width",
    "height",
    "color_mode",
    "file_size_bytes",
    "sha256",
    "decoded_pixel_sha256",
    "source_image_id",
]
SPLIT_FIELDS = MANIFEST_FIELDS + ["split"]


class AuditError(RuntimeError):
    """Raised when a required mapping, duplicate, or leakage check fails."""


def project_path(relative: Path | str, root: Path = PROJECT_ROOT) -> Path:
    return Path(root) / relative


def relative_posix(path: Path, root: Path = PROJECT_ROOT) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def source_image_id(filename: str) -> str:
    """Return the filename portion before ``_cell_<number>.png``.

    This identifies the microscope field image from which the cell crop was
    named. It is derived from the filename and is used as a source-image check.
    """
    match = re.match(r"^(.*)_cell_\d+\.png$", filename, flags=re.IGNORECASE)
    if not match:
        raise AuditError(f"Filename does not contain a cell suffix: {filename}")
    return match.group(1)


# ---------------------------------------------------------------------------
# Mapping files
# ---------------------------------------------------------------------------

@dataclass
class MappingRow:
    class_name: str
    line_number: int
    mapping_key: str
    filenames: list[str]
    trailing_empty_fields: int


def parse_mapping_file(path: Path, class_name: str) -> tuple[list[MappingRow], dict]:
    """Parse one official mapping file according to its observed structure.

    Each physical line is one mapping entry:
    ``<mapping key>,['<filename>', '<filename>', ...],,,``

    The filename list is not wrapped in CSV quotes, so a standard CSV reader
    splits the list at its internal commas. This parser reads each line as
    text, takes the text before the first comma as the key, and extracts the
    single-quoted filenames from the list.
    """
    path = Path(path)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    rows: list[MappingRow] = []
    problems: list[dict] = []

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            problems.append({"line": line_number, "problem": "blank line"})
            continue
        key, separator, remainder = line.partition(",")
        key = key.strip()
        if not separator:
            problems.append({"line": line_number, "problem": "no comma after mapping key", "key": key})
            continue

        list_match = re.match(r"^\[(.*)\](,*)$", remainder.strip(), flags=re.DOTALL)
        if not list_match:
            problems.append({"line": line_number, "problem": "filename list is not enclosed in [ ]", "key": key})
            continue

        list_body = list_match.group(1)
        quoted = re.findall(r"'([^']*)'", list_body)
        leftover = re.sub(r"'[^']*'", "", list_body)
        leftover = re.sub(r"[,\s]", "", leftover)
        if leftover:
            problems.append({
                "line": line_number,
                "problem": "unexpected text inside filename list",
                "key": key,
                "text": leftover[:100],
            })
        non_png = [name for name in quoted if not name.lower().endswith(".png")]
        if non_png:
            problems.append({"line": line_number, "problem": "quoted entry is not a PNG filename", "key": key, "entries": non_png[:5]})

        rows.append(
            MappingRow(
                class_name=class_name,
                line_number=line_number,
                mapping_key=key,
                filenames=quoted,
                trailing_empty_fields=len(list_match.group(2)),
            )
        )

    format_info = {
        "file": path.name,
        "class_name": class_name,
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "utf8_bom": raw.startswith(b"\xef\xbb\xbf"),
        "line_ending": "CRLF" if b"\r\n" in raw else "LF",
        "physical_lines": len(text.splitlines()),
        "parsed_rows": len(rows),
        "has_header_row": bool(rows) and not rows[0].filenames and rows[0].mapping_key.lower() in {"patient", "patient_id", "patientid"},
        "structure": "<mapping key>,['<filename>', ...]<optional trailing commas>",
        "trailing_empty_field_counts": dict(Counter(row.trailing_empty_fields for row in rows)),
        "problems": problems,
    }
    return rows, format_info


def load_mappings(root: Path = PROJECT_ROOT) -> tuple[dict[str, list[MappingRow]], dict[str, dict]]:
    mappings = {}
    formats = {}
    for class_name, info in MAPPING_FILES.items():
        path = project_path(MAPPING_DIR / info["filename"], root)
        if not path.is_file():
            raise AuditError(f"Required mapping file is missing: {relative_posix(path, root)}")
        rows, format_info = parse_mapping_file(path, class_name)
        if format_info["problems"]:
            raise AuditError(
                f"Mapping file {info['filename']} has parsing problems: {format_info['problems'][:5]}"
            )
        mappings[class_name] = rows
        formats[class_name] = format_info
    return mappings, formats


# ---------------------------------------------------------------------------
# Inventory and manifest
# ---------------------------------------------------------------------------

def inventory_raw_files(root: Path = PROJECT_ROOT) -> dict:
    inventory = {"classes": {}, "unexpected_files": [], "unexpected_directories": []}
    for class_name in CLASS_LABELS:
        folder = project_path(RAW_IMAGE_ROOT / class_name, root)
        if not folder.is_dir():
            raise AuditError(f"Dataset folder is missing: {RAW_IMAGE_ROOT.as_posix()}/{class_name}")
        png_files = []
        for entry in sorted(folder.iterdir(), key=lambda item: item.name):
            rel = relative_posix(entry, root)
            if entry.is_dir():
                inventory["unexpected_directories"].append(rel)
            elif entry.suffix.lower() == ".png":
                png_files.append(entry.name)
            else:
                inventory["unexpected_files"].append({
                    "relative_path": rel,
                    "size_bytes": entry.stat().st_size,
                    "reason": "Not a PNG file; reported and excluded from image processing.",
                })
        inventory["classes"][class_name] = {
            "folder": f"{RAW_IMAGE_ROOT.as_posix()}/{class_name}",
            "png_count": len(png_files),
            "png_files": png_files,
        }

    image_root = project_path(RAW_IMAGE_ROOT, root)
    for entry in sorted(image_root.iterdir(), key=lambda item: item.name):
        if entry.name not in CLASS_LABELS:
            target = inventory["unexpected_directories"] if entry.is_dir() else inventory["unexpected_files"]
            target.append(relative_posix(entry, root) if entry.is_dir() else {
                "relative_path": relative_posix(entry, root),
                "size_bytes": entry.stat().st_size,
                "reason": "Unexpected file beside the class folders.",
            })
    return inventory


def check_mapping_coverage(inventory: dict, mappings: dict[str, list[MappingRow]]) -> dict:
    report = {"classes": {}, "passed": True, "failures": []}
    for class_name, rows in mappings.items():
        local = set(inventory["classes"][class_name]["png_files"])
        occurrences: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            for filename in row.filenames:
                occurrences[filename].append(row.mapping_key)
        listed = set(occurrences)
        repeated = {name: keys for name, keys in occurrences.items() if len(keys) > 1}
        key_counts = Counter(row.mapping_key for row in rows)
        duplicate_keys = {key: count for key, count in key_counts.items() if count > 1}
        prefix_mismatch = [
            {"mapping_key": row.mapping_key, "filename": filename}
            for row in rows
            for filename in row.filenames
            if filename.split("_IMG_", 1)[0] != row.mapping_key
        ]
        class_report = {
            "mapping_rows": len(rows),
            "unique_mapping_keys": len(key_counts),
            "duplicate_mapping_keys": duplicate_keys,
            "mapped_filename_references": sum(len(keys) for keys in occurrences.values()),
            "unique_mapped_filenames": len(listed),
            "local_png_files": len(local),
            "local_png_files_mapped_exactly_once": sum(
                1 for name in local if len(occurrences.get(name, [])) == 1
            ),
            "local_png_files_without_mapping": sorted(local - listed),
            "mapped_filenames_missing_from_disk": sorted(listed - local),
            "filenames_listed_more_than_once": repeated,
            "filenames_whose_prefix_differs_from_mapping_key": prefix_mismatch,
            "empty_mapping_rows": [row.mapping_key for row in rows if not row.filenames],
        }
        failures = []
        if class_report["local_png_files_without_mapping"]:
            failures.append(f"{class_name}: local PNG files without a mapping")
        if class_report["mapped_filenames_missing_from_disk"]:
            failures.append(f"{class_name}: mapped filenames missing from disk")
        if repeated:
            failures.append(f"{class_name}: filenames listed more than once")
        if duplicate_keys:
            failures.append(f"{class_name}: mapping key repeated on multiple rows")
        if prefix_mismatch:
            failures.append(f"{class_name}: filename prefix differs from mapping key")
        if class_report["empty_mapping_rows"]:
            failures.append(f"{class_name}: empty mapping rows")
        class_report["failures"] = failures
        report["classes"][class_name] = class_report
        report["failures"].extend(failures)

    parasitized_names = {
        name for row in mappings["Parasitized"] for name in row.filenames
    }
    uninfected_names = {
        name for row in mappings["Uninfected"] for name in row.filenames
    }
    report["filenames_listed_in_both_class_mappings"] = sorted(parasitized_names & uninfected_names)
    report["passed"] = not report["failures"]
    return report


def canonical_patient_group(mapping_key: str) -> tuple[str, str]:
    """Map an original mapping key to a canonical patient group ID.

    Returns the group ID and the rule used.
    """
    match = PATIENT_TOKEN_PATTERN.match(mapping_key)
    tokens = ANY_P_TOKEN_PATTERN.findall(mapping_key)
    if match:
        if len(tokens) != 1:
            raise AuditError(f"Mapping key has an unexpected number of P tokens: {mapping_key}")
        number = int(match.group("p_number"))
        rule = "patient_token_P"
        if mapping_key in P8_MICROSCOPE_KEYS:
            rule = "patient_token_P8_microscope_merge"
        return f"P{number:03d}", rule
    if tokens:
        raise AuditError(f"Mapping key contains a P token in an unrecognized position: {mapping_key}")
    return f"UKEY_{mapping_key}", "uninfected_only_mapping_key_without_patient_token"


def inspect_grouping(mappings: dict[str, list[MappingRow]]) -> dict:
    key_classes: dict[str, set[str]] = defaultdict(set)
    key_images: dict[tuple[str, str], int] = {}
    for class_name, rows in mappings.items():
        for row in rows:
            key_classes[row.mapping_key].add(class_name)
            key_images[(class_name, row.mapping_key)] = len(row.filenames)

    assignments = []
    groups: dict[str, dict] = {}
    for key in sorted(key_classes):
        group_id, rule = canonical_patient_group(key)
        assignments.append({
            "mapping_key": key,
            "patient_group_id": group_id,
            "rule": rule,
            "classes": sorted(key_classes[key]),
            "parasitized_images": key_images.get(("Parasitized", key), 0),
            "uninfected_images": key_images.get(("Uninfected", key), 0),
        })
        group = groups.setdefault(group_id, {
            "patient_group_id": group_id,
            "mapping_keys": [],
            "rules": set(),
            "parasitized_images": 0,
            "uninfected_images": 0,
        })
        group["mapping_keys"].append(key)
        group["rules"].add(rule)
        group["parasitized_images"] += key_images.get(("Parasitized", key), 0)
        group["uninfected_images"] += key_images.get(("Uninfected", key), 0)

    # Compatibility across classes: a key present in both classes must receive
    # the same canonical ID regardless of which class file listed it.
    incompatible = []
    for key, classes in key_classes.items():
        ids = {canonical_patient_group(key)[0] for _ in classes}
        if len(ids) != 1:
            incompatible.append(key)

    p_numbers = defaultdict(set)
    c_numbers = defaultdict(set)
    for key in key_classes:
        match = PATIENT_TOKEN_PATTERN.match(key)
        if match:
            p_numbers[int(match.group("p_number"))].add(key)
        c_match = re.match(r"^C(\d+)", key)
        if c_match:
            c_numbers[int(c_match.group(1))].add(key)

    shared_p = {f"P{number}": sorted(keys) for number, keys in sorted(p_numbers.items()) if len(keys) > 1}
    shared_c = {f"C{number}": sorted(keys) for number, keys in sorted(c_numbers.items()) if len(keys) > 1}

    keys_with_p = {key for key in key_classes if PATIENT_TOKEN_PATTERN.match(key)}
    keys_without_p = set(key_classes) - keys_with_p
    c_with_p = {int(re.match(r"^C(\d+)", key).group(1)) for key in keys_with_p}
    c_without_p = {int(re.match(r"^C(\d+)", key).group(1)) for key in keys_without_p}

    group_rows = []
    composition = Counter()
    for group_id in sorted(groups):
        group = groups[group_id]
        if group["parasitized_images"] and group["uninfected_images"]:
            kind = "both_classes"
        elif group["parasitized_images"]:
            kind = "parasitized_only"
        else:
            kind = "uninfected_only"
        composition[kind] += 1
        group_rows.append({
            "patient_group_id": group_id,
            "mapping_keys": " | ".join(sorted(group["mapping_keys"])),
            "mapping_key_count": len(group["mapping_keys"]),
            "grouping_rule": " | ".join(sorted(group["rules"])),
            "class_composition": kind,
            "parasitized_images": group["parasitized_images"],
            "uninfected_images": group["uninfected_images"],
            "total_images": group["parasitized_images"] + group["uninfected_images"],
        })

    p8_keys_found = sorted(key for key in key_classes if key in P8_MICROSCOPE_KEYS)
    p8_groups = sorted({canonical_patient_group(key)[0] for key in p8_keys_found})

    multi_key_groups = [row for row in group_rows if row["mapping_key_count"] > 1]
    unexpected_multi = [
        row for row in multi_key_groups
        if set(row["mapping_keys"].split(" | ")) != set(P8_MICROSCOPE_KEYS)
    ]

    return {
        "original_mapping_keys_by_class": {
            class_name: len({row.mapping_key for row in rows})
            for class_name, rows in mappings.items()
        },
        "distinct_original_mapping_keys_across_classes": len(key_classes),
        "mapping_keys_present_in_both_classes": sum(1 for classes in key_classes.values() if len(classes) == 2),
        "mapping_keys_only_in_parasitized": sorted(key for key, classes in key_classes.items() if classes == {"Parasitized"}),
        "mapping_keys_only_in_uninfected": sorted(key for key, classes in key_classes.items() if classes == {"Uninfected"}),
        "canonical_patient_groups": len(groups),
        "canonical_groups_by_class_composition": dict(composition),
        "keys_with_patient_token": len(keys_with_p),
        "keys_without_patient_token": len(keys_without_p),
        "distinct_patient_token_numbers": len(p_numbers),
        "patient_token_number_range": [min(p_numbers), max(p_numbers)] if p_numbers else None,
        "patient_token_numbers_shared_by_multiple_keys": shared_p,
        "case_numbers_shared_by_multiple_keys": shared_c,
        "case_numbers_shared_between_keys_with_and_without_patient_token": sorted(c_with_p & c_without_p),
        "cross_class_incompatible_canonical_ids": incompatible,
        "p8_microscope_keys_found": p8_keys_found,
        "p8_canonical_groups": p8_groups,
        "p8_merge_reason": P8_MERGE_REASON,
        "groups_with_multiple_mapping_keys": multi_key_groups,
        "unexpected_multi_key_groups": unexpected_multi,
        "assignments": assignments,
        "groups": group_rows,
    }


def decoded_pixel_hash(image: Image.Image) -> str:
    """Hash decoded pixels together with color mode and dimensions."""
    digest = hashlib.sha256()
    digest.update(f"mode={image.mode};size={image.width}x{image.height};".encode("utf-8"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def build_manifest(inventory: dict, mappings: dict[str, list[MappingRow]], root: Path = PROJECT_ROOT) -> tuple[list[dict], list[dict]]:
    filename_to_key = {}
    for class_name, rows in mappings.items():
        for row in rows:
            for filename in row.filenames:
                filename_to_key[(class_name, filename)] = row.mapping_key

    records = []
    unreadable = []
    for class_name, label in CLASS_LABELS.items():
        folder_rel = f"{RAW_IMAGE_ROOT.as_posix()}/{class_name}"
        for filename in inventory["classes"][class_name]["png_files"]:
            relative_path = f"{folder_rel}/{filename}"
            path = project_path(relative_path, root)
            mapping_key = filename_to_key.get((class_name, filename))
            if mapping_key is None:
                raise AuditError(f"Image has no mapping entry: {relative_path}")
            group_id, _ = canonical_patient_group(mapping_key)
            record = {
                "relative_path": relative_path,
                "filename": filename,
                "class_name": class_name,
                "label": label,
                "mapping_key": mapping_key,
                "patient_group_id": group_id,
                "mapping_status": "mapped_exactly_once",
                "width": "",
                "height": "",
                "color_mode": "",
                "file_size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "decoded_pixel_sha256": "",
                "source_image_id": source_image_id(filename),
            }
            try:
                with Image.open(path) as image:
                    image.load()
                    record["width"] = image.width
                    record["height"] = image.height
                    record["color_mode"] = image.mode
                    record["decoded_pixel_sha256"] = decoded_pixel_hash(image)
            except Exception as exc:  # recorded so unreadable files are not dropped
                unreadable.append({"relative_path": relative_path, "error": f"{type(exc).__name__}: {exc}"})
            records.append(record)
    records.sort(key=lambda row: row["relative_path"])
    return records, unreadable


def duplicate_groups(records: list[dict], field: str) -> list[dict]:
    grouped = defaultdict(list)
    for record in records:
        if record[field]:
            grouped[record[field]].append(record)
    groups = []
    for value, members in sorted(grouped.items()):
        if len(members) < 2:
            continue
        labels = sorted({int(member["label"]) for member in members})
        patient_groups = sorted({member["patient_group_id"] for member in members})
        groups.append({
            "hash": value,
            "files": [member["relative_path"] for member in members],
            "labels": labels,
            "label_conflict": len(labels) > 1,
            "patient_groups": patient_groups,
            "crosses_patient_groups": len(patient_groups) > 1,
        })
    return groups


def check_duplicates(records: list[dict]) -> dict:
    byte_groups = duplicate_groups(records, "sha256")
    pixel_groups = duplicate_groups(records, "decoded_pixel_sha256")
    all_groups = byte_groups + pixel_groups
    return {
        "images_checked": len(records),
        "byte_identical": {
            "method": "SHA-256 of the file bytes",
            "duplicate_groups": len(byte_groups),
            "files_in_duplicate_groups": sum(len(group["files"]) for group in byte_groups),
            "groups_with_label_conflict": sum(group["label_conflict"] for group in byte_groups),
            "groups_crossing_patient_groups": sum(group["crosses_patient_groups"] for group in byte_groups),
            "groups": byte_groups,
        },
        "decoded_pixel_identical": {
            "method": "SHA-256 of color mode, width, height, and decoded pixel bytes",
            "duplicate_groups": len(pixel_groups),
            "files_in_duplicate_groups": sum(len(group["files"]) for group in pixel_groups),
            "groups_with_label_conflict": sum(group["label_conflict"] for group in pixel_groups),
            "groups_crossing_patient_groups": sum(group["crosses_patient_groups"] for group in pixel_groups),
            "groups": pixel_groups,
        },
        "label_conflicts": sum(group["label_conflict"] for group in all_groups),
        "duplicate_groups_crossing_patient_groups": sum(group["crosses_patient_groups"] for group in all_groups),
        "near_duplicate_detection": (
            "Not performed. Near-duplicate similarity is left as a possible later "
            "investigation and is not used to delete or exclude images."
        ),
    }


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def build_split_units(records: list[dict], duplicates: dict) -> tuple[dict[str, str], list[dict]]:
    """Join patient groups that are connected by exact duplicate images.

    If an exact duplicate group spans patient groups, those patient groups are
    placed in one split unit so the duplicates cannot cross splits.
    """
    parent = {record["patient_group_id"]: record["patient_group_id"] for record in records}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    path_to_group = {record["relative_path"]: record["patient_group_id"] for record in records}
    conflicts = []
    for kind in ("byte_identical", "decoded_pixel_identical"):
        for group in duplicates[kind]["groups"]:
            patient_groups = sorted({path_to_group[path] for path in group["files"]})
            if len(patient_groups) > 1:
                conflicts.append({"duplicate_type": kind, "patient_groups": patient_groups, "files": group["files"]})
                for other in patient_groups[1:]:
                    union(patient_groups[0], other)

    unit_of_group = {group: find(group) for group in parent}
    return unit_of_group, conflicts


def _group_statistics(records: list[dict], unit_of_group: dict[str, str]) -> dict[str, dict]:
    units = {}
    for record in records:
        unit = unit_of_group[record["patient_group_id"]]
        stats = units.setdefault(unit, {
            "unit_id": unit,
            "patient_groups": set(),
            "total": 0,
            0: 0,
            1: 0,
        })
        stats["patient_groups"].add(record["patient_group_id"])
        stats["total"] += 1
        stats[int(record["label"])] += 1
    for stats in units.values():
        if stats[0] and stats[1]:
            stats["stratum"] = "both_classes"
        elif stats[1]:
            stats["stratum"] = "parasitized_only"
        else:
            stats["stratum"] = "uninfected_only"
    return units


def _objective(state: dict, totals: dict) -> float:
    score = 0.0
    for split in SPLIT_NAMES:
        fraction = TARGET_FRACTIONS[split]
        for metric in ("total", 0, 1, "groups"):
            target = totals[metric] * fraction
            if totals[metric] == 0:
                continue
            score += ((state[split][metric] - target) / totals[metric]) ** 2
    return score


def assign_split_units(units: dict[str, dict], seed: int = SPLIT_SEED) -> dict[str, str]:
    """Assign whole split units to train, validation, and test.

    Units are handled separately within each class-composition stratum.
    Within a stratum, units are shuffled with the fixed seed and then ordered
    from largest to smallest. Each unit goes to the split that gives the
    smallest squared deviation from the 70/15/15 targets for image count,
    class counts, and group count. A deterministic local search then tries
    moving one unit or swapping two units while the objective improves.
    """
    rng = random.Random(seed)
    totals = {
        "total": sum(unit["total"] for unit in units.values()),
        0: sum(unit[0] for unit in units.values()),
        1: sum(unit[1] for unit in units.values()),
        "groups": len(units),
    }
    state = {
        split: {"total": 0, 0: 0, 1: 0, "groups": 0}
        for split in SPLIT_NAMES
    }
    assignment: dict[str, str] = {}

    def add(unit, split, sign):
        state[split]["total"] += sign * unit["total"]
        state[split][0] += sign * unit[0]
        state[split][1] += sign * unit[1]
        state[split]["groups"] += sign

    strata = sorted({unit["stratum"] for unit in units.values()})
    for stratum_index, stratum in enumerate(strata):
        members = sorted(unit_id for unit_id, unit in units.items() if unit["stratum"] == stratum)
        stratum_rng = random.Random(seed + 1000 * (stratum_index + 1))
        stratum_rng.shuffle(members)
        members.sort(key=lambda unit_id: units[unit_id]["total"], reverse=True)
        for unit_id in members:
            unit = units[unit_id]
            best_split = None
            best_score = None
            for split in SPLIT_NAMES:
                add(unit, split, 1)
                score = _objective(state, totals)
                add(unit, split, -1)
                if best_score is None or score < best_score - 1e-15:
                    best_score = score
                    best_split = split
            add(unit, best_split, 1)
            assignment[unit_id] = best_split

    # Local improvement. Candidate order is fixed, so the result is reproducible.
    improved = True
    while improved:
        improved = False
        current = _objective(state, totals)
        unit_ids = sorted(units)
        for unit_id in unit_ids:
            source = assignment[unit_id]
            for target in SPLIT_NAMES:
                if target == source:
                    continue
                add(units[unit_id], source, -1)
                add(units[unit_id], target, 1)
                score = _objective(state, totals)
                if score < current - 1e-15 and all(state[s]["groups"] > 0 for s in SPLIT_NAMES):
                    assignment[unit_id] = target
                    current = score
                    improved = True
                    source = target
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
                score = _objective(state, totals)
                if score < current - 1e-15:
                    assignment[first] = split_b
                    assignment[second] = split_a
                    current = score
                    improved = True
                else:
                    add(units[first], split_b, -1)
                    add(units[second], split_a, -1)
                    add(units[first], split_a, 1)
                    add(units[second], split_b, 1)
    del rng
    return assignment


SPLIT_METHOD = "stratum_group_quotas"
SPLIT_ARCHIVE_DIR = Path("data/splits/archive/phase2_patient_aware_split")

QUOTA_METHOD_DESCRIPTION = (
    "Whole canonical patient groups are assigned to one split. Groups are separated "
    "into strata by class composition: groups with both classes, and groups with only "
    "uninfected images. Each stratum receives group-count quotas for training, "
    "validation, and test by the largest-remainder rule applied to the 70/15/15 targets. "
    "Ties in the fractional remainders are broken by the split order training, validation, "
    "test. Within each stratum, group IDs are sorted, shuffled with a seed derived from "
    "42, and ordered from largest to smallest by image count. Each group is placed in the "
    "split with the lowest objective among the splits whose quota for that stratum is not "
    "yet full. The objective is the sum of squared relative deviations from the 70/15/15 "
    "targets for total images, uninfected images, parasitized images, and number of groups, "
    "plus the squared relative deviations of each stratum's group counts from its quotas. "
    "A deterministic local search then swaps two groups from the same stratum that are in "
    "different splits whenever that lowers the objective. Swaps within a stratum preserve "
    "the quotas. Moves of a single group between splits are not used, because they would "
    "change the quota counts. Exact-duplicate groups that connect different patient groups "
    "would be joined into one split unit before assignment. Model performance is not used."
)


def stratum_group_quotas(units: dict[str, dict]) -> dict[str, dict[str, int]]:
    """Allocate each stratum's groups to splits by the largest-remainder rule.

    Each split's exact share is the stratum size multiplied by its target
    fraction. The integer parts are assigned first. Remaining groups go to the
    splits with the largest fractional remainders. Equal remainders are resolved
    by the order training, validation, test.
    """
    quotas = {}
    for stratum in sorted({unit["stratum"] for unit in units.values()}):
        count = sum(1 for unit in units.values() if unit["stratum"] == stratum)
        raw = {split: count * TARGET_FRACTIONS[split] for split in SPLIT_NAMES}
        quota = {split: int(raw[split]) for split in SPLIT_NAMES}
        remaining = count - sum(quota.values())
        order = sorted(
            SPLIT_NAMES,
            key=lambda split: (-(raw[split] - quota[split]), SPLIT_NAMES.index(split)),
        )
        for split in order[:remaining]:
            quota[split] += 1
        quotas[stratum] = quota
    return quotas


def assign_split_units_with_quotas(
    units: dict[str, dict], seed: int = SPLIT_SEED
) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """Assign whole groups using the predeclared stratum group quotas.

    This is the alternative proposed by the phase 3 split review and adopted
    in phase 4 before model training. It follows the same calculation as
    ``proposed_alternative`` in ``src/review_splits.py``.
    """
    totals = {
        "total": sum(unit["total"] for unit in units.values()),
        0: sum(unit[0] for unit in units.values()),
        1: sum(unit[1] for unit in units.values()),
        "groups": len(units),
    }
    quotas = stratum_group_quotas(units)
    state = {split: {"total": 0, 0: 0, 1: 0, "groups": 0} for split in SPLIT_NAMES}
    stratum_counts = {stratum: {split: 0 for split in SPLIT_NAMES} for stratum in quotas}
    assignment: dict[str, str] = {}

    def add(unit, split, sign):
        state[split]["total"] += sign * unit["total"]
        state[split][0] += sign * unit[0]
        state[split][1] += sign * unit[1]
        state[split]["groups"] += sign

    def score_now():
        score = _objective(state, totals)
        for stratum, quota in quotas.items():
            size = sum(quota.values())
            for split in SPLIT_NAMES:
                score += ((stratum_counts[stratum][split] - quota[split]) / size) ** 2
        return score

    for stratum_index, stratum in enumerate(sorted(quotas)):
        members = sorted(unit_id for unit_id, unit in units.items() if unit["stratum"] == stratum)
        random.Random(seed + 1000 * (stratum_index + 1)).shuffle(members)
        # Stable sort: groups with equal image counts keep the shuffled order.
        members.sort(key=lambda unit_id: units[unit_id]["total"], reverse=True)
        for unit_id in members:
            unit = units[unit_id]
            best_split = None
            best_score = None
            for split in SPLIT_NAMES:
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
            if best_split is None:
                raise AuditError(f"No split has remaining quota for stratum {stratum}.")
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
                # Swapping groups from different strata would change the quotas.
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


def quota_counts(units: dict[str, dict], assignment: dict[str, str]) -> dict[str, dict[str, int]]:
    counts = {
        stratum: {split: 0 for split in SPLIT_NAMES}
        for stratum in sorted({unit["stratum"] for unit in units.values()})
    }
    for unit_id, split in assignment.items():
        counts[units[unit_id]["stratum"]][split] += 1
    return counts


def create_split_rows(records: list[dict], unit_of_group: dict[str, str], assignment: dict[str, str]) -> dict[str, list[dict]]:
    splits = {name: [] for name in SPLIT_NAMES}
    for record in records:
        split = assignment[unit_of_group[record["patient_group_id"]]]
        row = dict(record)
        row["split"] = split
        splits[split].append(row)
    for name in SPLIT_NAMES:
        splits[name].sort(key=lambda row: row["relative_path"])
    return splits


def summarize_splits(splits: dict[str, list[dict]], manifest: list[dict]) -> dict:
    total_images = len(manifest)
    summary = {"total_images": total_images, "splits": {}}
    for name in SPLIT_NAMES:
        rows = splits[name]
        labels = Counter(int(row["label"]) for row in rows)
        count = len(rows)
        summary["splits"][name] = {
            "images": count,
            "patient_groups": len({row["patient_group_id"] for row in rows}),
            "mapping_keys": len({row["mapping_key"] for row in rows}),
            "uninfected_images": labels.get(0, 0),
            "parasitized_images": labels.get(1, 0),
            "uninfected_percentage_of_split": round(100 * labels.get(0, 0) / count, 2) if count else None,
            "parasitized_percentage_of_split": round(100 * labels.get(1, 0) / count, 2) if count else None,
            "target_fraction": TARGET_FRACTIONS[name],
            "actual_fraction": round(count / total_images, 4) if total_images else None,
            "target_images": round(total_images * TARGET_FRACTIONS[name], 1),
            "groups_with_both_classes": len({
                row["patient_group_id"] for row in rows
                if any(int(other["label"]) == 1 and other["patient_group_id"] == row["patient_group_id"] for other in rows)
                and any(int(other["label"]) == 0 and other["patient_group_id"] == row["patient_group_id"] for other in rows)
            }),
            "uninfected_only_groups": len(
                {row["patient_group_id"] for row in rows if row["patient_group_id"].startswith("UKEY_")}
            ),
        }
    return summary


# ---------------------------------------------------------------------------
# Leakage checks
# ---------------------------------------------------------------------------

def _overlap(sets_by_split: dict[str, set]) -> dict:
    overlaps = {}
    names = list(SPLIT_NAMES)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = sorted(sets_by_split.get(first, set()) & sets_by_split.get(second, set()))
            overlaps[f"{first} & {second}"] = {"count": len(shared), "examples": shared[:10]}
    return overlaps


def run_leakage_checks(
    splits: dict[str, list[dict]],
    manifest: list[dict],
    inventory: dict | None = None,
) -> dict:
    checks = []

    def record(name, passed, details, basis):
        checks.append({"check": name, "passed": bool(passed), "basis": basis, "details": details})

    # 1. Same image path in multiple splits, including repeated paths within one split.
    path_splits = defaultdict(set)
    path_counts = Counter()
    for name, rows in splits.items():
        for row in rows:
            path_splits[row["relative_path"]].add(name)
            path_counts[(name, row["relative_path"])] += 1
    paths_in_multiple = sorted(path for path, names in path_splits.items() if len(names) > 1)
    repeated_within = sorted(f"{name}:{path}" for (name, path), count in path_counts.items() if count > 1)
    record(
        "same_image_path_in_multiple_splits",
        not paths_in_multiple and not repeated_within,
        {
            "paths_in_more_than_one_split": len(paths_in_multiple),
            "examples": paths_in_multiple[:10],
            "paths_repeated_within_one_split": len(repeated_within),
            "repeated_examples": repeated_within[:10],
        },
        "verified from split file contents",
    )

    # 2. Patient group overlap.
    groups_by_split = {name: {row["patient_group_id"] for row in rows} for name, rows in splits.items()}
    group_overlap = _overlap(groups_by_split)
    record(
        "same_patient_group_in_multiple_splits",
        all(item["count"] == 0 for item in group_overlap.values()),
        {
            "patient_groups_per_split": {name: len(groups) for name, groups in groups_by_split.items()},
            "pairwise_overlap": group_overlap,
        },
        "verified using canonical patient_group_id",
    )

    # 3. Original mapping key overlap.
    keys_by_split = {name: {row["mapping_key"] for row in rows} for name, rows in splits.items()}
    key_overlap = _overlap(keys_by_split)
    record(
        "same_original_mapping_key_in_multiple_splits",
        all(item["count"] == 0 for item in key_overlap.values()),
        {"pairwise_overlap": key_overlap},
        "verified using original mapping keys",
    )

    # 4. Exact duplicate groups.
    duplicate_details = {}
    duplicate_ok = True
    for field, label in (("sha256", "byte_identical"), ("decoded_pixel_sha256", "decoded_pixel_identical")):
        hash_splits = defaultdict(set)
        hash_counts = Counter()
        for name, rows in splits.items():
            for row in rows:
                if row.get(field):
                    hash_splits[row[field]].add(name)
                    hash_counts[row[field]] += 1
        duplicate_hashes = {value for value, count in hash_counts.items() if count > 1}
        crossing = sorted(value for value in duplicate_hashes if len(hash_splits[value]) > 1)
        duplicate_details[label] = {
            "duplicate_groups_in_assigned_images": len(duplicate_hashes),
            "duplicate_groups_in_more_than_one_split": len(crossing),
            "examples": crossing[:10],
        }
        if crossing:
            duplicate_ok = False
    record(
        "same_exact_duplicate_group_in_multiple_splits",
        duplicate_ok,
        duplicate_details,
        "verified from file SHA-256 and decoded-pixel SHA-256 stored for each image",
    )

    # 5. Missing or unexpected images.
    manifest_paths = {row["relative_path"] for row in manifest}
    assigned_paths = set(path_splits)
    missing = sorted(manifest_paths - assigned_paths)
    unexpected = sorted(assigned_paths - manifest_paths)
    disk_missing_from_manifest = []
    if inventory is not None:
        disk_paths = {
            f"{RAW_IMAGE_ROOT.as_posix()}/{class_name}/{filename}"
            for class_name, info in inventory["classes"].items()
            for filename in info["png_files"]
        }
        disk_missing_from_manifest = sorted(disk_paths - manifest_paths)
        manifest_missing_from_disk = sorted(manifest_paths - disk_paths)
    else:
        manifest_missing_from_disk = []
    record(
        "image_missing_from_assigned_dataset",
        not missing and not unexpected and not disk_missing_from_manifest and not manifest_missing_from_disk,
        {
            "manifest_images": len(manifest_paths),
            "assigned_images": len(assigned_paths),
            "manifest_images_missing_from_splits": len(missing),
            "missing_examples": missing[:10],
            "assigned_images_not_in_manifest": len(unexpected),
            "unexpected_examples": unexpected[:10],
            "disk_png_files_missing_from_manifest": len(disk_missing_from_manifest),
            "manifest_images_missing_from_disk": len(manifest_missing_from_disk),
        },
        "verified by comparing split files, the manifest, and PNG files on disk",
    )

    # 6. Label consistency.
    inconsistent = []
    for source_name, rows in [("manifest", manifest), *splits.items()]:
        for row in rows:
            expected = CLASS_LABELS.get(row["class_name"])
            folder_class = Path(row["relative_path"]).parent.name
            try:
                label = int(row["label"])
            except (TypeError, ValueError):
                label = None
            if expected is None or label != expected or folder_class != row["class_name"]:
                inconsistent.append({
                    "source": source_name,
                    "relative_path": row["relative_path"],
                    "class_name": row["class_name"],
                    "label": row["label"],
                    "folder": folder_class,
                })
            if source_name != "manifest" and row.get("split") != source_name:
                inconsistent.append({
                    "source": source_name,
                    "relative_path": row["relative_path"],
                    "problem": f"split column is {row.get('split')}",
                })
    record(
        "class_label_inconsistent_with_label_mapping",
        not inconsistent,
        {
            "label_mapping": CLASS_LABELS,
            "inconsistent_rows": len(inconsistent),
            "examples": inconsistent[:10],
        },
        "verified against 0 = Uninfected, 1 = Parasitized, and the class folder name",
    )

    # 7. Both classes present in every split.
    class_presence = {}
    absent = []
    for name in SPLIT_NAMES:
        labels = Counter(int(row["label"]) for row in splits.get(name, []))
        class_presence[name] = {
            "Uninfected": labels.get(0, 0),
            "Parasitized": labels.get(1, 0),
        }
        for class_name, label in CLASS_LABELS.items():
            if labels.get(label, 0) == 0:
                absent.append(f"{name}: {class_name}")
    record(
        "class_absent_from_split",
        not absent,
        {"class_counts": class_presence, "absent": absent},
        "verified from labels in each split",
    )

    # 8. Source microscope image identifier.
    source_by_split = {
        name: {row["source_image_id"] for row in rows}
        for name, rows in splits.items()
    }
    source_overlap = _overlap(source_by_split)
    record(
        "same_source_image_in_multiple_splits",
        all(item["count"] == 0 for item in source_overlap.values()),
        {
            "source_images_per_split": {name: len(values) for name, values in source_by_split.items()},
            "pairwise_overlap": source_overlap,
        },
        "verified from the filename portion before '_cell_<number>.png'",
    )

    # 9. Files referenced by splits exist.
    missing_files = []
    for name, rows in splits.items():
        for row in rows:
            if Path(row["relative_path"]).is_absolute() or "\\" in row["relative_path"]:
                missing_files.append({"relative_path": row["relative_path"], "problem": "path is not project-relative with forward slashes"})
            elif not project_path(row["relative_path"]).is_file():
                missing_files.append({"relative_path": row["relative_path"], "problem": "file does not exist"})
    record(
        "split_paths_exist_and_are_relative",
        not missing_files,
        {"problems": len(missing_files), "examples": missing_files[:10]},
        "verified on the local filesystem",
    )

    return {
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }


def assert_leakage_checks(result: dict) -> None:
    failed = [check["check"] for check in result["checks"] if not check["passed"]]
    if failed:
        raise AuditError("Leakage checks failed: " + ", ".join(failed))


def load_saved_splits(root: Path = PROJECT_ROOT) -> dict[str, list[dict]]:
    splits = {}
    for name in SPLIT_NAMES:
        path = project_path(SPLITS_DIR / f"{name}.csv", root)
        if not path.is_file():
            raise AuditError(f"Saved split is missing: {SPLITS_DIR.as_posix()}/{name}.csv")
        splits[name] = read_csv(path)
    return splits
